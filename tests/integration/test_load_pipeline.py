"""Load, round-trip fidelity, rollback, idempotency and monitoring against a real PostgreSQL."""

from __future__ import annotations

import hashlib
from decimal import Decimal
from pathlib import Path

import pyarrow.compute as pc
import pyarrow.parquet as pq
import pytest
from sqlalchemy import Engine, text

from mgip.exceptions import DataValidationError, PipelineError
from mgip.generation.schema import TABLE_ORDER
from mgip.pipeline.loader import load_run
from mgip.pipeline.validate import validate_and_record
from tests.fixtures.runs import copy_run, corrupt, read_manifest, set_values
from tests.integration.conftest import core_counts, table_digest

pytestmark = pytest.mark.integration


def last_run(engine: Engine, command: str = "load") -> dict:  # type: ignore[type-arg]
    with engine.connect() as conn:
        row = (
            conn.execute(
                text(
                    "SELECT * FROM ops.pipeline_runs WHERE command = :c ORDER BY pipeline_run_id DESC LIMIT 1"
                ),
                {"c": command},
            )
            .mappings()
            .one()
        )
    return dict(row)


def test_load_matches_manifest(
    app_engine: Engine, validated_run: Path, workspace: dict[str, Path]
) -> None:
    result = load_run(validated_run, app_engine, workspace["processed"])
    manifest = read_manifest(validated_run)
    assert core_counts(app_engine) == manifest["row_counts"]
    assert result.row_counts == manifest["row_counts"]
    assert all(v == 0 for v in result.assertions.values()) and len(result.assertions) >= 9
    run = last_run(app_engine)
    assert run["status"] == "succeeded" and run["rows_loaded"] == sum(
        manifest["row_counts"].values()
    )
    assert run["dataset_fingerprint"] == manifest["dataset_fingerprint"]
    assert run["completed_at"] is not None and run["error_message"] is None


def test_round_trip_fidelity(
    app_engine: Engine, validated_run: Path, workspace: dict[str, Path]
) -> None:
    load_run(validated_run, app_engine, workspace["processed"])
    orders = pq.read_table(validated_run / "orders.parquet")
    sessions = pq.read_table(validated_run / "sessions.parquet")
    with app_engine.connect() as conn:
        # Decimal money is exact (Decimal sums compare equal, no float)
        db_total = conn.execute(text("SELECT sum(total_amount) FROM core.orders")).scalar_one()
        assert isinstance(db_total, Decimal)
        assert db_total == pc.sum(orders.column("total_amount")).as_py()
        assert (
            conn.execute(
                text(
                    "SELECT numeric_scale FROM information_schema.columns WHERE "
                    "table_schema='core' AND table_name='orders' AND column_name='total_amount'"
                )
            ).scalar_one()
            == 2
        )
        # Nullable ids stay NULL (not 0, not float)
        assert (
            conn.execute(
                text("SELECT count(*) FROM core.orders WHERE session_id IS NULL")
            ).scalar_one()
            == orders.column("session_id").null_count
        )
        assert (
            conn.execute(
                text("SELECT count(*) FROM core.sessions WHERE customer_id IS NULL")
            ).scalar_one()
            == sessions.column("customer_id").null_count
        )
        # Timestamps keep the exact UTC instant to the microsecond
        first = conn.execute(
            text("SELECT order_ts FROM core.orders WHERE order_id = 1")
        ).scalar_one()
        assert (
            first
            == orders.filter(pc.equal(orders.column("order_id"), 1)).column("order_ts")[0].as_py()
        )
        assert first.utcoffset().total_seconds() == 0
        # Dates and booleans
        dates = conn.execute(
            text(
                "SELECT min(promised_delivery_date), max(promised_delivery_date) "
                "FROM core.shipments"
            )
        ).one()
        ship = pq.read_table(validated_run / "shipments.parquet").column("promised_delivery_date")
        assert (dates[0], dates[1]) == (pc.min(ship).as_py(), pc.max(ship).as_py())
        bots = conn.execute(
            text("SELECT count(*) FROM core.sessions WHERE is_bot_traffic")
        ).scalar_one()
        assert bots == pc.sum(sessions.column("is_bot_traffic")).as_py()


def test_idempotent_reload(
    app_engine: Engine, validated_run: Path, workspace: dict[str, Path]
) -> None:
    load_run(validated_run, app_engine, workspace["processed"])
    before = {
        t: table_digest(app_engine, t, k)
        for t, k in (("orders", "order_id"), ("reviews", "review_id"), ("payments", "payment_id"))
    }
    counts_before = core_counts(app_engine)
    second = load_run(validated_run, app_engine, workspace["processed"])
    assert second.replaced is not None and second.replaced["run_id"] == validated_run.name
    assert core_counts(app_engine) == counts_before  # replaced, not appended
    after = {
        t: table_digest(app_engine, t, k)
        for t, k in (("orders", "order_id"), ("reviews", "review_id"), ("payments", "payment_id"))
    }
    assert after == before


@pytest.mark.parametrize(
    ("table", "mutate", "message"),
    [
        # last table in load order: everything before it was already COPYed in this transaction
        ("reviews", lambda t: set_values(t, "rating", {0: 9}), "ck_reviews_rating"),
        (
            "order_items",
            lambda t: set_values(t, "product_id", {0: 10**9}),
            "fk_order_items_product_seller",
        ),
        ("returns", lambda t: t.slice(0, t.num_rows - 1), "Row counts differ"),
    ],
    ids=["check_constraint", "foreign_key", "row_count"],
)
def test_failed_load_rolls_back_completely(
    app_engine: Engine,
    validated_run: Path,
    workspace: dict[str, Path],
    table: str,
    mutate,
    message: str,  # type: ignore[no-untyped-def]
) -> None:
    load_run(validated_run, app_engine, workspace["processed"])
    counts = core_counts(app_engine)
    digest = table_digest(app_engine, "orders", "order_id")
    bad = mutate(pq.read_table(validated_run / f"{table}.parquet"))
    with pytest.raises(Exception, match=message):
        load_run(validated_run, app_engine, workspace["processed"], table_overrides={table: bad})
    assert core_counts(app_engine) == counts  # previous data fully intact
    assert table_digest(app_engine, "orders", "order_id") == digest
    run = last_run(app_engine)
    assert run["status"] == "failed" and message.split(maxsplit=1)[0] in run["error_message"]
    assert run["completed_at"] is not None and run["rows_loaded"] is None


def test_post_load_assertion_failure_rolls_back(
    app_engine: Engine, validated_run: Path, workspace: dict[str, Path]
) -> None:
    """A change that satisfies every per-row CHECK but breaks a cross-table rule (line prices no
    longer add up to the order subtotal) must be caught by sql/quality/core and rolled back."""
    load_run(validated_run, app_engine, workspace["processed"])
    counts = core_counts(app_engine)
    items = pq.read_table(validated_run / "order_items.parquet")
    price, total, qty = (
        items.column(c)[0].as_py() for c in ("unit_price", "line_total", "quantity")
    )
    bad = set_values(
        set_values(items, "unit_price", {0: price + Decimal("1.00")}),
        "line_total",
        {0: total + qty * Decimal("1.00")},
    )
    with pytest.raises(PipelineError, match="01_order_totals_match_lines"):
        load_run(
            validated_run, app_engine, workspace["processed"], table_overrides={"order_items": bad}
        )
    assert core_counts(app_engine) == counts
    assert last_run(app_engine)["status"] == "failed"


def test_load_requires_passing_validation(
    app_engine: Engine, validated_run: Path, workspace: dict[str, Path], tmp_path: Path
) -> None:
    unvalidated = copy_run(validated_run, workspace["raw"], "it_unvalidated")
    with pytest.raises(PipelineError, match="No validation report"):
        load_run(unvalidated, app_engine, workspace["processed"])
    assert last_run(app_engine)["status"] == "failed"


def test_checksum_mismatch_blocks_load(
    app_engine: Engine, validated_run: Path, workspace: dict[str, Path]
) -> None:
    tampered = copy_run(validated_run, workspace["raw"], "it_tampered")
    (workspace["processed"] / "it_tampered").mkdir(exist_ok=True)
    (workspace["processed"] / "it_tampered" / "validation_report.json").write_bytes(
        (workspace["processed"] / validated_run.name / "validation_report.json").read_bytes()
    )
    path = tampered / "customers.parquet"
    data = bytearray(path.read_bytes())
    data[len(data) // 2] ^= 0xFF  # flip one byte after validation
    path.write_bytes(bytes(data))
    counts = core_counts(app_engine)
    with pytest.raises(DataValidationError, match="sha256"):
        load_run(tampered, app_engine, workspace["processed"])
    assert core_counts(app_engine) == counts


def test_validate_records_results_in_ops(
    app_engine: Engine, validated_run: Path, workspace: dict[str, Path]
) -> None:
    result, _, pid = validate_and_record(validated_run, workspace["processed"], app_engine)
    assert result.passed and pid is not None
    with app_engine.connect() as conn:
        run = conn.execute(
            text("SELECT status, error_message FROM ops.pipeline_runs WHERE pipeline_run_id = :p"),
            {"p": pid},
        ).one()
        n, n_failed = conn.execute(
            text(
                "SELECT count(*), count(*) FILTER (WHERE NOT passed) "
                "FROM ops.data_quality_results WHERE pipeline_run_id = :p"
            ),
            {"p": pid},
        ).one()
    assert run == ("succeeded", None)
    assert n == len(result.checks) and n_failed == 0


def test_failed_validation_is_recorded_as_failed(
    app_engine: Engine, validated_run: Path, workspace: dict[str, Path]
) -> None:
    bad = corrupt(
        validated_run,
        workspace["raw"],
        "it_bad_totals",
        "orders",
        lambda t: set_values(
            t, "total_amount", {0: t.column("total_amount")[0].as_py() + Decimal("0.01")}
        ),
    )
    result, _, pid = validate_and_record(bad, workspace["processed"], app_engine)
    assert not result.passed
    with app_engine.connect() as conn:
        status, error = conn.execute(
            text("SELECT status, error_message FROM ops.pipeline_runs WHERE pipeline_run_id = :p"),
            {"p": pid},
        ).one()
        failed = (
            conn.execute(
                text(
                    "SELECT check_name FROM ops.data_quality_results WHERE pipeline_run_id = :p "
                    "AND NOT passed"
                ),
                {"p": pid},
            )
            .scalars()
            .all()
        )
    assert status == "failed" and "error-level" in error
    assert any("total = subtotal" in name for name in failed)
    with pytest.raises(PipelineError, match="did not pass"):
        load_run(bad, app_engine, workspace["processed"])


def test_no_run_left_running(app_engine: Engine) -> None:
    with app_engine.connect() as conn:
        assert (
            conn.execute(
                text("SELECT count(*) FROM ops.pipeline_runs WHERE status = 'running'")
            ).scalar_one()
            == 0
        )


def test_monitoring_invariants_enforced_by_db(app_engine: Engine) -> None:
    """The ops table itself refuses a 'succeeded' row with an error, or a 'failed' row without one."""
    from sqlalchemy.exc import IntegrityError  # noqa: PLC0415

    for status, error in (("succeeded", "boom"), ("failed", None)):
        with pytest.raises(IntegrityError), app_engine.begin() as conn:
            conn.execute(
                text(
                    "INSERT INTO ops.pipeline_runs (run_id, command, status, completed_at, error_message) "
                    "VALUES ('x', 'load', :s, now(), :e)"
                ),
                {"s": status, "e": error},
            )


def test_all_constraints_validated(app_engine: Engine) -> None:
    with app_engine.connect() as conn:
        rows = conn.execute(
            text(
                "SELECT contype, count(*), bool_and(convalidated) FROM pg_constraint c "
                "JOIN pg_namespace n ON n.oid = c.connamespace WHERE n.nspname = 'core' GROUP BY contype"
            )
        ).all()
    kinds = {r[0]: (r[1], r[2]) for r in rows}
    assert kinds["p"][0] == len(TABLE_ORDER)  # one PK per table
    # Exact counts: sql/ddl/001_core.sql (18 FK, 55 CHECK, 5 UNIQUE) + 004 (5 lifecycle CHECKs).
    # NOT NULL is not a pg_constraint row in PG 16.
    assert (kinds["f"][0], kinds["c"][0], kinds["u"][0]) == (18, 55 + 5, 5)
    assert all(valid for _, valid in kinds.values())


def test_core_digest_changes_with_different_seed(
    app_engine: Engine, workspace: dict[str, Path]
) -> None:
    """Sanity check that the digest really reflects content (avoids a vacuous idempotency test)."""
    from mgip.validation.validator import validate_run, write_report  # noqa: PLC0415
    from tests.fixtures.runs import make_run  # noqa: PLC0415

    other = make_run(workspace["raw"], "it_small_s8", seed=8)
    write_report(validate_run(other), workspace["processed"])
    load_run(other, app_engine, workspace["processed"])
    digest = table_digest(app_engine, "orders", "order_id")
    assert digest != hashlib.md5(b"").hexdigest()  # noqa: S324
    assert core_counts(app_engine) == read_manifest(other)["row_counts"]
