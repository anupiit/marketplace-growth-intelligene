"""Validation gate: typed reads and deliberately corrupted runs (no database needed)."""

from __future__ import annotations

from collections.abc import Callable
from decimal import Decimal
from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
import pytest

from mgip.analytics.kpi_catalog import load_kpi_catalog
from mgip.exceptions import DataValidationError
from mgip.generation.schema import MONEY, TABLES
from mgip.validation.reader import read_table, to_typed_frame, verify_run_files
from mgip.validation.validator import ValidationResult, read_report, validate_run, write_report
from tests.fixtures.runs import (
    copy_run,
    corrupt,
    make_run,
    read_manifest,
    rewrite_table,
    set_values,
)


@pytest.fixture(scope="session")
def good_run(tmp_path_factory: pytest.TempPathFactory) -> Path:
    return make_run(tmp_path_factory.mktemp("runs"))


@pytest.fixture(scope="session")
def good_result(good_run: Path) -> ValidationResult:
    return validate_run(good_run)


def failing(result: ValidationResult) -> list[str]:
    return [f"[{c.family}] {c.name}" for c in result.errors]


def assert_blocked(result: ValidationResult, family: str, contains: str) -> None:
    assert not result.passed
    hits = [c for c in result.errors if c.family == family and contains in c.name]
    assert hits, failing(result)


# ------------------------------------------------------------------ valid ingestion
def test_valid_run_passes_every_check(good_result: ValidationResult) -> None:
    assert good_result.passed, failing(good_result)
    families = {c.family for c in good_result.checks}
    assert {
        "integrity",
        "config",
        "schema",
        "primary_key",
        "foreign_key",
        "timestamp",
        "business",
        "attribution",
        "reviews",
        "db_parity",
    } <= families
    assert len(good_result.checks) > 200


def test_report_is_machine_readable(good_result: ValidationResult, tmp_path: Path) -> None:
    write_report(good_result, tmp_path)
    report = read_report(tmp_path, good_result.run_id)
    assert report is not None
    assert report["passed"] is True and report["n_errors"] == 0
    assert report["dataset_fingerprint"] == good_result.manifest["dataset_fingerprint"]
    assert all(
        {"family", "name", "severity", "passed", "violations"} <= set(c) for c in report["checks"]
    )


# ------------------------------------------------------------------ typed reads
def test_typed_frame_preserves_types(good_run: Path) -> None:
    m = read_manifest(good_run)
    orders = to_typed_frame(read_table(good_run, m, "orders"), TABLES["orders"])
    assert str(orders["order_id"].dtype) == "int64"
    assert str(orders["session_id"].dtype) == "Int64"  # nullable id, never float64
    assert orders["session_id"].isna().any()
    assert isinstance(orders["total_amount"].dtype, pd.ArrowDtype)
    assert pa.types.is_decimal(orders["total_amount"].dtype.pyarrow_dtype)
    assert str(orders["order_ts"].dtype) == "datetime64[us, UTC]"
    reviews = to_typed_frame(read_table(good_run, m, "reviews"), TABLES["reviews"])
    assert str(reviews["order_item_id"].dtype) == "Int64"


def test_decimals_are_exact(good_run: Path) -> None:
    m = read_manifest(good_run)
    table = read_table(good_run, m, "order_items")
    assert table.schema.field("line_total").type == MONEY
    frame = to_typed_frame(table, TABLES["order_items"])
    exact = sum(Decimal(str(v)) for v in table.column("line_total").to_pylist())
    assert Decimal(str(pc.sum(table.column("line_total")).as_py())) == exact
    assert frame["line_total"].iloc[0] == table.column("line_total")[0].as_py()


# ------------------------------------------------------------------ integrity
def test_checksum_mismatch_blocks_parsing(good_run: Path, tmp_path: Path) -> None:
    run = corrupt(
        good_run,
        tmp_path,
        "tampered",
        "orders",
        lambda t: set_values(t, "currency", {0: "EUR"}),
        refresh=False,
    )
    files = verify_run_files(run)
    assert not files.ok
    assert any("sha256" in i.name for i in files.issues)
    result = validate_run(run)
    assert_blocked(result, "integrity", "orders: sha256")
    assert {c.family for c in result.checks} == {"integrity"}  # nothing parsed after a bad checksum


def test_missing_manifest_is_rejected(good_run: Path, tmp_path: Path) -> None:
    run = copy_run(good_run, tmp_path, "no_manifest")
    (run / "manifest.json").unlink()
    with pytest.raises(DataValidationError, match=r"manifest\.json not found"):
        validate_run(run)


def test_invalid_schema_type_is_rejected(good_run: Path, tmp_path: Path) -> None:
    def widen_money(t: pa.Table) -> pa.Table:
        i = t.schema.get_field_index("line_total")
        return t.set_column(
            i,
            pa.field("line_total", pa.decimal128(12, 3), nullable=False),
            t.column(i).cast(pa.decimal128(12, 3)),
        )

    result = validate_run(corrupt(good_run, tmp_path, "bad_type", "order_items", widen_money))
    assert_blocked(result, "integrity", "order_items: Parquet schema matches contract")


def test_float_money_is_rejected(good_run: Path, tmp_path: Path) -> None:
    def to_float(t: pa.Table) -> pa.Table:
        i = t.schema.get_field_index("total_amount")
        return t.set_column(
            i,
            pa.field("total_amount", pa.float64(), nullable=False),
            t.column(i).cast(pa.float64()),
        )

    result = validate_run(corrupt(good_run, tmp_path, "float_money", "orders", to_float))
    assert_blocked(result, "integrity", "orders: Parquet schema")


def test_missing_column_is_rejected(good_run: Path, tmp_path: Path) -> None:
    result = validate_run(
        corrupt(good_run, tmp_path, "drop_col", "payments", lambda t: t.drop_columns(["paid_ts"]))
    )
    assert_blocked(result, "integrity", "payments: Parquet schema")


def test_row_count_mismatch_is_rejected(good_run: Path, tmp_path: Path) -> None:
    run = copy_run(good_run, tmp_path, "rowcount")
    rewrite_table(run, "returns", lambda t: t.slice(0, t.num_rows - 1))
    m = read_manifest(run)
    m["row_counts"]["returns"] += 1  # manifest claims one more row than the file has
    (run / "manifest.json").write_text(__import__("json").dumps(m), encoding="utf-8")
    assert_blocked(validate_run(run), "integrity", "returns: row count")


# ------------------------------------------------------------------ data-level corruption
def _dup_pk(t: pa.Table) -> pa.Table:
    return set_values(t, "customer_id", {1: t.column("customer_id")[0].as_py()})


def _orphan_product(t: pa.Table) -> pa.Table:
    return set_values(t, "product_id", {0: 10**9})


def _delivered_before_shipped(t: pa.Table) -> pa.Table:
    row = next(i for i, v in enumerate(t.column("delivered_ts").to_pylist()) if v is not None)
    shipped = t.column("shipped_ts")[row].as_py()
    return set_values(t, "delivered_ts", {row: shipped - pd.Timedelta(days=2)})


def _review_wrong_customer(t: pa.Table) -> pa.Table:
    row = next(i for i, v in enumerate(t.column("verified_purchase").to_pylist()) if v)
    return set_values(t, "customer_id", {row: (t.column("customer_id")[row].as_py() % 600) + 1})


def _review_product_seller_mismatch(t: pa.Table) -> pa.Table:
    return set_values(t, "seller_id", {0: (t.column("seller_id")[0].as_py() % 40) + 1})


def _verified_without_line(t: pa.Table) -> pa.Table:
    row = next(i for i, v in enumerate(t.column("verified_purchase").to_pylist()) if v)
    return set_values(t, "order_item_id", {row: None})


def _total_off_by_cent(t: pa.Table) -> pa.Table:
    v = t.column("total_amount")[0].as_py()
    return set_values(t, "total_amount", {0: v + Decimal("0.01")})


def _line_total_wrong(t: pa.Table) -> pa.Table:
    v = t.column("line_total")[0].as_py()
    return set_values(t, "line_total", {0: v + Decimal("1.00")})


def _bad_status(t: pa.Table) -> pa.Table:
    return set_values(t, "order_status", {0: "teleported"})


def _null_in_not_null(t: pa.Table) -> pa.Table:
    # Parquet can't store NULL in a non-nullable field, so a producer bug shows up as a
    # nullable field that contains NULLs. That breaks the schema contract.
    i = t.schema.get_field_index("city")
    values = t.column("city").to_pylist()
    values[0] = None
    return t.set_column(
        i, pa.field("city", pa.string(), nullable=True), pa.array(values, type=pa.string())
    )


def _order_before_signup(t: pa.Table) -> pa.Table:
    return set_values(t, "order_ts", {0: pd.Timestamp("2022-06-01", tz="UTC").to_pydatetime()})


CASES: list[tuple[str, str, Callable[[pa.Table], pa.Table], str, str]] = [
    ("duplicate_pk", "customers", _dup_pk, "primary_key", "customers.customer_id unique"),
    (
        "orphan_fk",
        "order_items",
        _orphan_product,
        "foreign_key",
        "order_items.product_id -> products",
    ),
    (
        "invalid_timestamp",
        "shipments",
        _delivered_before_shipped,
        "timestamp",
        "delivered_ts >= shipped_ts",
    ),
    ("order_before_window", "orders", _order_before_signup, "timestamp", "order_ts within"),
    (
        "review_wrong_customer",
        "reviews",
        _review_wrong_customer,
        "reviews",
        "verified reviewer is the order's customer",
    ),
    (
        "review_product_seller",
        "reviews",
        _review_product_seller_mismatch,
        "foreign_key",
        "reviews.(product_id, seller_id)",
    ),
    (
        "verified_without_line",
        "reviews",
        _verified_without_line,
        "reviews",
        "verified_purchase = (order_item_id IS NOT NULL)",
    ),
    (
        "order_total",
        "orders",
        _total_off_by_cent,
        "business",
        "total = subtotal - discount + shipping + tax",
    ),
    (
        "line_total",
        "order_items",
        _line_total_wrong,
        "business",
        "line_total = quantity * unit_price - discount_amount",
    ),
    ("enum_domain", "orders", _bad_status, "schema", "orders.order_status: isin"),
    ("null_in_not_null", "customers", _null_in_not_null, "integrity", "customers: Parquet schema"),
]


@pytest.mark.parametrize(
    ("run_id", "table", "fn", "family", "contains"), CASES, ids=[c[0] for c in CASES]
)
def test_corruption_is_detected(
    good_run: Path,
    tmp_path: Path,
    run_id: str,
    table: str,
    fn: Callable[[pa.Table], pa.Table],
    family: str,
    contains: str,
) -> None:
    assert_blocked(validate_run(corrupt(good_run, tmp_path, run_id, table, fn)), family, contains)


def test_invalid_attribution_bot_checkout_is_detected(good_run: Path, tmp_path: Path) -> None:
    sessions = pq.read_table(good_run / "sessions.parquet")
    bots = sessions.filter(pc.field("is_bot_traffic"))
    bot_id, bot_start = (
        bots.column("session_id")[0].as_py(),
        bots.column("session_start_ts")[0].as_py(),
    )

    def link_to_bot(t: pa.Table) -> pa.Table:
        return set_values(set_values(t, "session_id", {0: bot_id}), "order_ts", {0: bot_start})

    result = validate_run(corrupt(good_run, tmp_path, "bot_order", "orders", link_to_bot))
    assert_blocked(result, "attribution", "no order references a bot session")


def test_invalid_attribution_outside_window_is_detected(good_run: Path, tmp_path: Path) -> None:
    """Moving an attributed order 2 h after its session breaks agreement with the intended scenario."""
    orders = pq.read_table(good_run / "orders.parquet")
    row = next(i for i, v in enumerate(orders.column("session_id").to_pylist()) if v is not None)
    ts = orders.column("order_ts")[row].as_py()

    def shift(t: pa.Table) -> pa.Table:
        return set_values(t, "order_ts", {row: ts + pd.Timedelta(hours=2)})

    result = validate_run(corrupt(good_run, tmp_path, "attr_window", "orders", shift))
    assert_blocked(result, "attribution", "reference attribution agrees with generator intent")


def test_changed_kpi_rules_are_detected(good_run: Path) -> None:
    catalog = load_kpi_catalog()
    changed = catalog.model_copy(
        update={
            "conversion_attribution": catalog.conversion_attribution.model_copy(
                update={"attribution_window_minutes": 45}
            )
        }
    )
    assert_blocked(validate_run(good_run, catalog=changed), "config", "attribution rules unchanged")


def test_warnings_do_not_block(good_result: ValidationResult) -> None:
    warn_names = [c.name for c in good_result.checks if c.severity == "warning"]
    assert warn_names  # distributional checks exist and are classified as warnings
    assert all(
        c.family == "seller_quality"
        or "within" in c.name
        or "exist" in c.name
        or "convert" in c.name
        for c in good_result.checks
        if c.severity == "warning"
    )


def test_pandera_catches_nulls_in_typed_frame(good_run: Path) -> None:
    """Nullability is also enforced on the typed view (defense in depth beyond the Arrow schema)."""
    from mgip.generation.config import GeneratorConfig  # noqa: PLC0415
    from mgip.validation.schemas import build_schemas, run_pandera  # noqa: PLC0415

    m = read_manifest(good_run)
    snap = __import__("json").loads((good_run / "config_snapshot.json").read_text(encoding="utf-8"))
    schemas = build_schemas(
        GeneratorConfig.model_validate(snap["generation_config"]), load_kpi_catalog()
    )
    frame = to_typed_frame(read_table(good_run, m, "customers"), TABLES["customers"])
    frame.loc[0, "city"] = None
    results = run_pandera({"customers": frame}, {"customers": schemas["customers"]})
    assert any("not_nullable" in r["name"] and r["violations"] > 0 for r in results)


def test_duplicate_keys_fail_closed(good_run: Path, tmp_path: Path) -> None:
    """Checks that cannot be evaluated on corrupted data are errors, never silent passes."""
    result = validate_run(corrupt(good_run, tmp_path, "dup_fail_closed", "customers", _dup_pk))
    assert not result.passed
    assert all(not c.passed for c in result.checks if "could be evaluated" in c.name)
