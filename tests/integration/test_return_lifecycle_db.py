"""Phase 5B database side: migration 004, legacy (schema 2.0.0) runs, lifecycle CHECKs.

* A genuine 2.0.0 run is built by downgrading the fixture run (lifecycle columns dropped, config
  snapshot without the lifecycle block, manifest marked 2.0.0). It must validate, load with
  NULL (unknown) lifecycle timestamps and lifecycle_version 1, and keep the Phase 4 risk rule.
* Migration: clean database (inside a rolled-back transaction), down -> up on loaded data with
  row and key preservation, and the rollback's refusal while full-lifecycle rows exist.
* Invalid lifecycle combinations are rejected by PostgreSQL itself.
"""

from __future__ import annotations

import json
from collections.abc import Iterator
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq
import pytest
from sqlalchemy import Engine, text
from sqlalchemy.exc import DBAPIError, IntegrityError

from mgip.analytics import kpi_reference as kref
from mgip.config.settings import PROJECT_ROOT
from mgip.db.ddl import apply_ddl, ddl_files
from mgip.generation.config import GeneratorConfig
from mgip.generation.schema import LIFECYCLE_COLUMNS, SCHEMA_V2_0, TABLES
from mgip.generation.writer import CONFIG_SNAPSHOT, MANIFEST
from mgip.pipeline.loader import load_run
from mgip.pipeline.transform import run_transform
from mgip.validation.validator import validate_run, write_report
from tests.fixtures.runs import copy_run, refresh_manifest
from tests.integration.mart_helpers import ref_params
from tests.integration.risk_helpers import risk_mismatches

pytestmark = pytest.mark.integration

ROLLBACK = PROJECT_ROOT / "sql" / "rollback" / "004_core_return_lifecycle_down.sql"
MIGRATION_VERSION = "core-2.1.0-return-lifecycle"
LEGACY_COLUMNS = [c for c in TABLES["returns"].column_names if c not in LIFECYCLE_COLUMNS]
ORIGINAL_FP = (
    "SELECT count(*), md5(string_agg(concat_ws('|', return_id, order_item_id, requested_ts, "
    "return_reason, return_status, refund_amount, received_ts), ',' ORDER BY return_id)) "
    "FROM core.returns"
)


def downgrade_to_2_0(src: Path, dst_root: Path, run_id: str) -> Path:
    run = copy_run(src, dst_root, run_id)
    path = run / "returns.parquet"
    pq.write_table(pq.read_table(path).select(LEGACY_COLUMNS), path, compression="zstd")
    snap_path = run / CONFIG_SNAPSHOT
    snap = json.loads(snap_path.read_text(encoding="utf-8"))
    snap["generation_config"]["assumptions"]["returns"].pop("lifecycle", None)
    snap_path.write_text(json.dumps(snap, indent=2), encoding="utf-8")
    m = json.loads((run / MANIFEST).read_text(encoding="utf-8"))
    m["schema_version"] = SCHEMA_V2_0
    m["generator_version"] = "0.1.0"
    m["config_hash"] = GeneratorConfig.model_validate(snap["generation_config"]).fingerprint()
    (run / MANIFEST).write_text(json.dumps(m, indent=2), encoding="utf-8")
    refresh_manifest(run)
    return run


@pytest.fixture(scope="module")
def legacy_run(validated_run: Path, workspace: dict[str, Path]) -> Path:
    run = downgrade_to_2_0(validated_run, workspace["raw"], "it_small_s7_legacy")
    result = validate_run(run)
    assert result.passed, [f"{c.name}: {c.detail}" for c in result.errors]
    write_report(result, workspace["processed"])
    return run


@pytest.fixture(scope="module")
def restore(app_engine: Engine, validated_run: Path, workspace: dict[str, Path]) -> Iterator[None]:
    yield
    apply_ddl(app_engine)
    load_run(validated_run, app_engine, workspace["processed"])
    run_transform(app_engine, workspace["raw"])


@pytest.fixture
def legacy_db(
    app_engine: Engine, legacy_run: Path, workspace: dict[str, Path], restore: None
) -> Engine:
    load_run(legacy_run, app_engine, workspace["processed"])
    return app_engine


@pytest.fixture
def full_db(
    app_engine: Engine, validated_run: Path, workspace: dict[str, Path], restore: None
) -> Engine:
    load_run(validated_run, app_engine, workspace["processed"])
    return app_engine


def returns_columns(engine: Engine) -> list[str]:
    with engine.connect() as conn:
        return list(
            conn.execute(
                text(
                    "SELECT column_name FROM information_schema.columns WHERE table_schema = 'core' "
                    "AND table_name = 'returns' ORDER BY ordinal_position"
                )
            ).scalars()
        )


def fingerprint(engine: Engine) -> tuple[str, ...]:
    """Row count + md5 over every original (2.0.0) column, in a connection that is closed again."""
    with engine.connect() as conn:
        return tuple(map(str, conn.execute(text(ORIGINAL_FP)).one()))


def scalar(engine: Engine, sql: str) -> object:
    with engine.connect() as conn:
        return conn.execute(text(sql)).scalar_one()


# --------------------------------------------------------------------------------- legacy runs
def test_legacy_run_loads_with_unknown_lifecycle(legacy_db: Engine, validated_run: Path) -> None:
    with legacy_db.connect() as conn:
        lc = conn.execute(
            text(
                "SELECT lifecycle_version, count(*), count(approved_ts), count(rejected_ts), "
                "count(refunded_ts) FROM core.returns GROUP BY 1"
            )
        ).all()
        loaded = pd.read_sql(
            text(f"SELECT {', '.join(LEGACY_COLUMNS)} FROM core.returns ORDER BY return_id"),
            conn,
            coerce_float=False,
        )
    n = pq.read_metadata(validated_run / "returns.parquet").num_rows
    assert [tuple(r) for r in lc] == [(1, n, 0, 0, 0)], "unknown timestamps stay NULL"
    source = pq.read_table(validated_run / "returns.parquet").select(LEGACY_COLUMNS).to_pandas()
    assert loaded["return_id"].tolist() == source["return_id"].tolist()
    assert loaded["return_status"].tolist() == source["return_status"].tolist()


def test_legacy_seller_risk_keeps_the_phase4_rule(
    legacy_db: Engine, workspace: dict[str, Path]
) -> None:
    run_transform(legacy_db, workspace["raw"])  # all mart assertions (incl. 24) must pass
    problems, _ = risk_mismatches(legacy_db, kref.load_core(legacy_db), ref_params(legacy_db))
    assert problems == []
    hist = scalar(
        legacy_db,
        "SELECT count(*) FROM mart.seller_risk_rule_tiers t JOIN mart.kpi_params p ON true "
        "WHERE t.snapshot_date < p.snapshot_date AND t.seller_fault_return_lines <> ("
        "  SELECT count(*) FROM mart.fct_order_items i WHERE i.seller_id = t.seller_id "
        "  AND i.order_ts >= t.window_start AND i.order_ts < t.window_end "
        "  AND i.seller_fault_return_request_ts < t.snapshot_date)",
    )
    assert hist == 0, "legacy: a request counts whatever its undated final status"


def test_legacy_future_rejection_cannot_change_past_snapshots(
    legacy_db: Engine, workspace: dict[str, Path]
) -> None:
    """Phase 4 invariance on undated rows: rejecting everything only affects the data end."""
    run_transform(legacy_db, workspace["raw"])
    with legacy_db.connect() as conn:
        dates = (
            conn.execute(
                text("SELECT DISTINCT snapshot_date FROM mart.seller_risk_rule_tiers ORDER BY 1")
            )
            .scalars()
            .all()
        )
    s = str(dates[len(dates) // 2])
    cols = "seller_id, snapshot_date, seller_fault_return_lines, defect_lines, risk_tier"
    q = f"SELECT {cols} FROM mart.seller_risk_rule_tiers WHERE snapshot_date <= DATE '{s}' ORDER BY 2, 1"
    with legacy_db.connect() as conn:
        before = pd.read_sql(text(q), conn)
    with legacy_db.begin() as conn:
        conn.execute(
            text(
                "UPDATE core.returns SET return_status = 'rejected', refund_amount = NULL, "
                "received_ts = NULL WHERE return_status <> 'rejected'"
            )
        )
        conn.execute(
            text("DELETE FROM core.returns WHERE requested_ts >= CAST(:s AS timestamptz)"), {"s": s}
        )
    run_transform(legacy_db, workspace["raw"])
    with legacy_db.connect() as conn:
        pd.testing.assert_frame_equal(before, pd.read_sql(text(q), conn))


# --------------------------------------------------------------------------------- migration
def test_migration_down_and_up_preserves_rows_and_keys(legacy_db: Engine) -> None:
    fp_before = fingerprint(legacy_db)
    with legacy_db.begin() as conn:
        conn.exec_driver_sql(ROLLBACK.read_text(encoding="utf-8"))
    assert returns_columns(legacy_db) == LEGACY_COLUMNS, "down: back to the 2.0.0 shape"
    assert (
        scalar(
            legacy_db,
            f"SELECT count(*) FROM ops.schema_migrations WHERE version = '{MIGRATION_VERSION}'",
        )
        == 0
    )
    apply_ddl(legacy_db)  # up again, on existing data (the path the FULL database took)
    assert returns_columns(legacy_db) == TABLES["returns"].column_names
    with legacy_db.connect() as conn:
        fp_after = tuple(map(str, conn.execute(text(ORIGINAL_FP)).one()))
        versions = conn.execute(
            text("SELECT lifecycle_version, count(*) FROM core.returns GROUP BY 1")
        ).all()
        pk = conn.execute(
            text("SELECT count(DISTINCT return_id) = count(*) FROM core.returns")
        ).scalar_one()
    assert fp_after == fp_before, "every original column of every row is preserved"
    assert [v for v, _ in versions] == [1] and pk
    apply_ddl(legacy_db)  # idempotent
    assert fingerprint(legacy_db) == fp_before


def test_rollback_refuses_while_full_lifecycle_rows_exist(full_db: Engine) -> None:
    with pytest.raises(DBAPIError, match="full-lifecycle rows"), full_db.begin() as conn:
        conn.exec_driver_sql(ROLLBACK.read_text(encoding="utf-8"))
    assert returns_columns(full_db) == TABLES["returns"].column_names


def test_migration_on_a_clean_database(app_engine: Engine, restore: None) -> None:
    """Rebuild core + ops from nothing inside one transaction, then roll it back."""
    with app_engine.connect() as conn:
        trans = conn.begin()
        try:
            # mgip_app may not create schemas (least privilege), so empty them instead
            conn.exec_driver_sql(
                "DO $$ DECLARE t record; BEGIN "
                "FOR t IN SELECT schemaname, tablename FROM pg_tables "
                "WHERE schemaname IN ('core', 'ops') LOOP "
                "EXECUTE 'DROP TABLE IF EXISTS ' || quote_ident(t.schemaname) || '.' "
                "|| quote_ident(t.tablename) || ' CASCADE'; "
                "END LOOP; END $$;"
            )
            assert (
                conn.execute(
                    text("SELECT count(*) FROM pg_tables WHERE schemaname IN ('core', 'ops')")
                ).scalar_one()
                == 0
            )
            for path in ddl_files():
                conn.exec_driver_sql(path.read_text(encoding="utf-8"))
            cols = (
                conn.execute(
                    text(
                        "SELECT column_name FROM information_schema.columns WHERE table_schema = 'core' "
                        "AND table_name = 'returns' ORDER BY ordinal_position"
                    )
                )
                .scalars()
                .all()
            )
            checks = set(
                conn.execute(
                    text(
                        "SELECT conname FROM pg_constraint WHERE conrelid = 'core.returns'::regclass"
                    )
                ).scalars()
            )
            versions = set(
                conn.execute(text("SELECT version FROM ops.schema_migrations")).scalars()
            )
            default = conn.execute(
                text(
                    "SELECT column_default FROM information_schema.columns WHERE table_schema = 'core' "
                    "AND table_name = 'returns' AND column_name = 'lifecycle_version'"
                )
            ).scalar_one()
        finally:
            trans.rollback()
    assert list(cols) == TABLES["returns"].column_names
    assert {
        "ck_returns_lifecycle_state",
        "ck_returns_lifecycle_chronology",
        "ck_returns_decision_exclusive",
        "ck_returns_legacy_undated",
    } <= checks
    assert MIGRATION_VERSION in versions and default is None


# --------------------------------------------------------------------------------- CHECKs
INVALID = {
    "approved and rejected": "UPDATE core.returns SET rejected_ts = approved_ts "
    "WHERE return_id = (SELECT min(return_id) FROM core.returns WHERE return_status = 'approved')",
    "refunded without receipt": "UPDATE core.returns SET received_ts = NULL "
    "WHERE return_id = (SELECT min(return_id) FROM core.returns WHERE return_status = 'refunded')",
    "refund before receipt": "UPDATE core.returns SET refunded_ts = received_ts - interval '1 hour' "
    "WHERE return_id = (SELECT min(return_id) FROM core.returns WHERE return_status = 'refunded')",
    "receipt before approval": "UPDATE core.returns SET approved_ts = received_ts + interval '1 hour' "
    "WHERE return_id = (SELECT min(return_id) FROM core.returns WHERE return_status = 'received')",
    "approval before request": "UPDATE core.returns SET approved_ts = requested_ts - interval '1 hour' "
    "WHERE return_id = (SELECT min(return_id) FROM core.returns WHERE return_status = 'approved')",
    "rejected without rejected_ts": "UPDATE core.returns SET rejected_ts = NULL "
    "WHERE return_id = (SELECT min(return_id) FROM core.returns WHERE return_status = 'rejected')",
    "rejected but received": "UPDATE core.returns SET return_status = 'rejected', rejected_ts = approved_ts, "
    "approved_ts = NULL WHERE return_id = (SELECT min(return_id) FROM core.returns "
    "WHERE return_status = 'received')",
    "pending with a decision": "UPDATE core.returns SET return_status = 'requested' "
    "WHERE return_id = (SELECT min(return_id) FROM core.returns WHERE return_status = 'approved')",
    "legacy row with a timestamp": "UPDATE core.returns SET lifecycle_version = 1 "
    "WHERE return_id = (SELECT min(return_id) FROM core.returns WHERE return_status = 'approved')",
    "unknown lifecycle version": "UPDATE core.returns SET lifecycle_version = 3 "
    "WHERE return_id = (SELECT min(return_id) FROM core.returns)",
    "missing lifecycle version": "INSERT INTO core.returns (return_id, order_item_id, requested_ts, "
    "return_reason, return_status) SELECT max(return_id) + 1, min(order_item_id), now(), 'damaged', "
    "'requested' FROM core.returns",
}


def test_valid_rows_load_and_invalid_combinations_are_rejected(full_db: Engine) -> None:
    rejected = []
    for name, sql in INVALID.items():
        with pytest.raises(IntegrityError), full_db.begin() as conn:
            assert conn.execute(text(sql)).rowcount == 1, f"{name}: the case must hit one row"
        rejected.append(name)
    assert rejected == list(INVALID)
    statuses = scalar(full_db, "SELECT count(DISTINCT return_status) FROM core.returns")
    assert statuses == 5, "every lifecycle state is present (and accepted) in the fixture run"
