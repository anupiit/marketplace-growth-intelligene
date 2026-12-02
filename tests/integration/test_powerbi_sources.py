"""Phase 6: every object the Power BI model imports is readable by mgip_bi, relationship keys are
clean, and the presentation views reconcile (mart assertion 25 also runs in every transform)."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
from sqlalchemy import Engine, text
from sqlalchemy.exc import DBAPIError

from mgip.config.settings import PROJECT_ROOT
from mgip.pipeline.loader import load_run
from mgip.pipeline.transform import run_transform

sys.path.insert(0, str(PROJECT_ROOT / "powerbi" / "build"))
from model_spec import MODEL
from verify_sources import DERIVED, EXTRA_SOURCE

pytestmark = pytest.mark.integration


@pytest.fixture(scope="module")
def built(app_engine: Engine, validated_run: Path, workspace: dict[str, Path]) -> Engine:
    load_run(validated_run, app_engine, workspace["processed"])
    run_transform(app_engine, workspace["raw"])
    return app_engine


def test_bi_role_reads_every_imported_object_and_column(built: Engine, bi_engine: Engine) -> None:
    with bi_engine.connect() as conn:
        for t in MODEL.tables:
            have = set(
                conn.execute(
                    text(
                        "SELECT column_name FROM information_schema.columns WHERE table_schema = 'mart' "
                        "AND table_name = :t"
                    ),
                    {"t": t.mart_object},
                ).scalars()
            )
            need = {c.source for c in t.columns} - DERIVED.get(t.name, set()) | EXTRA_SOURCE.get(
                t.name, set()
            )
            assert need <= have, (t.name, sorted(need - have))
            conn.execute(text(f"SELECT * FROM mart.{t.mart_object} LIMIT 1")).all()


def test_relationship_keys_are_unique_and_complete(built: Engine, bi_engine: Engine) -> None:
    by_name = {t.name: t for t in MODEL.tables}
    with bi_engine.connect() as conn:
        for r in MODEL.relationships:
            ft, tt = by_name[r.from_table], by_name[r.to_table]
            fcol = next(c.source for c in ft.columns if c.name == r.from_column)
            tcol = next(c.source for c in tt.columns if c.name == r.to_column)
            dup = conn.execute(
                text(f"SELECT count(*) - count(DISTINCT {tcol}) FROM mart.{tt.mart_object}")
            ).scalar_one()
            orphan = conn.execute(
                text(
                    f"SELECT count(*) FROM mart.{ft.mart_object} f WHERE f.{fcol} IS NOT NULL AND NOT EXISTS "
                    f"(SELECT 1 FROM mart.{tt.mart_object} d WHERE d.{tcol} = f.{fcol})"
                )
            ).scalar_one()
            assert (dup, orphan) == (0, 0), r


def test_bi_views_reconcile_and_cover_every_seller(built: Engine, bi_engine: Engine) -> None:
    with bi_engine.connect() as conn:
        s = conn.execute(
            text(
                "SELECT sum(eligible_sessions), sum(converted_sessions) FROM mart.bi_sessions_daily"
            )
        ).one()
        d = conn.execute(
            text("SELECT sum(eligible_sessions), sum(converted_sessions) FROM mart.agg_daily_kpis")
        ).one()
        assert tuple(s) == tuple(d)
        n, sellers = conn.execute(
            text("SELECT count(*), count(DISTINCT seller_id) FROM mart.bi_seller_risk_latest")
        ).one()
        tiers = conn.execute(
            text(
                "SELECT count(*) FROM mart.seller_risk_rule_tiers t JOIN mart.kpi_params p "
                "ON t.snapshot_date = p.snapshot_date"
            )
        ).scalar_one()
        assert n == sellers == tiers > 0
        bad = conn.execute(
            text(
                "SELECT count(*) FROM mart.bi_seller_risk_latest WHERE ml_probability IS NOT NULL "
                "AND risk_tier NOT IN ('low', 'medium')"
            )
        ).scalar_one()
        assert bad == 0, "only the model population can carry a probability"


@pytest.mark.parametrize("role", ["bi", "agent"])
def test_consumers_cannot_write_bi_views(
    built: Engine, role: str, request: pytest.FixtureRequest
) -> None:
    engine: Engine = request.getfixturevalue(f"{role}_engine")
    with pytest.raises(DBAPIError), engine.begin() as conn:
        conn.execute(text("CREATE OR REPLACE VIEW mart.bi_sessions_daily AS SELECT 1 AS x"))


# ---------------------------------------------------------------- date semantics (fix 2026-11-23)
TIMESTAMP_ALLOWLIST = {
    ("MLModel", "trained_at")
}  # informational; TransformColumnTypes accepts both forms


def test_imported_date_columns_are_database_dates(built: Engine, bi_engine: Engine) -> None:
    """Every model date column is a PostgreSQL DATE, so Power Query never converts a timestamp."""
    with bi_engine.connect() as conn:
        for t in MODEL.tables:
            types = dict(
                conn.execute(
                    text(
                        "SELECT column_name, data_type FROM information_schema.columns "
                        "WHERE table_schema = 'mart' AND table_name = :t"
                    ),
                    {"t": t.mart_object},
                ).all()
            )
            for c in t.columns:
                if c.dtype == "dateTime" and (t.name, c.source) not in TIMESTAMP_ALLOWLIST:
                    assert types.get(c.source) == "date", (t.name, c.source, types.get(c.source))


@pytest.mark.parametrize("session_tz", ["UTC", "Asia/Kolkata", "America/Los_Angeles"])
def test_customer_purchase_dates_are_utc_dates(
    built: Engine, bi_engine: Engine, session_tz: str
) -> None:
    """Computed independently in Python from the TIMESTAMPTZ values; any session time zone."""
    from datetime import UTC  # noqa: PLC0415

    with bi_engine.connect() as conn:
        conn.exec_driver_sql(f"SET TIME ZONE '{session_tz}'")
        rows = conn.execute(
            text(
                "SELECT first_occasion_ts, last_occasion_ts, first_purchase_date, last_purchase_date "
                "FROM mart.bi_customer_profile"
            )
        ).all()
    assert rows
    for f_ts, l_ts, f_d, l_d in rows:
        assert f_d == f_ts.astimezone(UTC).date() and l_d == l_ts.astimezone(UTC).date()


def test_local_time_conversion_would_shift_dates_and_nulls_stay_null(
    built: Engine, bi_engine: Engine
) -> None:
    """Why the dates are computed in SQL: a local-time datetime (what older connectors deliver) gives a
    different date for evening-UTC purchases. NULL maps to NULL; the source columns are NOT NULL."""
    with bi_engine.connect() as conn:
        shifted = conn.execute(
            text(
                "SELECT count(*) FROM mart.bi_customer_profile "
                "WHERE (first_occasion_ts AT TIME ZONE 'Asia/Kolkata')::date <> first_purchase_date"
            )
        ).scalar_one()
        null_maps = conn.execute(
            text("SELECT (NULL::timestamptz AT TIME ZONE 'UTC')::date IS NULL")
        ).scalar_one()
        nullable = conn.execute(
            text(
                "SELECT string_agg(column_name || '=' || is_nullable, ',') FROM information_schema.columns "
                "WHERE table_schema = 'mart' AND table_name = 'agg_customer_profile' "
                "AND column_name IN ('first_occasion_ts', 'last_occasion_ts')"
            )
        ).scalar_one()
    assert shifted > 0, "the local-time pitfall exists in this data"
    assert null_maps is True
    assert nullable == "first_occasion_ts=NO,last_occasion_ts=NO" or set(nullable.split(",")) == {
        "first_occasion_ts=NO",
        "last_occasion_ts=NO",
    }
