"""Phase 7C: semantic layer and KPI templates end to end on POSTGRES_TEST_DB (small synthetic run).

Templates run as mgip_agent through the Phase 7B validator and executor; oracles are read as the
owner from the approved views. Also covers the agent-only monthly sessions view and its security.
"""

from __future__ import annotations

from pathlib import Path

import pytest
from sqlalchemy import Engine, text
from sqlalchemy.exc import DBAPIError

from mgip.agent.errors import AgentError, ErrorCode
from mgip.agent.semantic.catalog import SemanticLayer, load_semantic_layer
from mgip.agent.semantic.service import run_kpi_query, run_template
from mgip.agent.sql.guard import validate_sql
from mgip.agent.sql.policy import ValidatorPolicy, policy_from_database
from mgip.db.sqlrun import assertion_violations
from mgip.pipeline.loader import load_run
from mgip.pipeline.transform import MART_ASSERTIONS_DIR, run_transform
from tests.integration.semantic_checks import check_all

pytestmark = pytest.mark.integration

ASSERTION_27 = MART_ASSERTIONS_DIR / "27_agent_sessions_monthly.sql"
SESSION_COLUMNS = {
    "month_start", "dimension", "dimension_value", "sessions", "eligible_sessions",
    "converted_sessions", "cart_sessions", "abandoned_cart_sessions", "attributed_orders",
    "is_suppressed",
}  # fmt: skip
SESSION_ORDER = [
    "month_start", "dimension", "dimension_value", "sessions", "eligible_sessions",
    "converted_sessions", "cart_sessions", "abandoned_cart_sessions", "attributed_orders",
    "is_suppressed",
]  # fmt: skip


@pytest.fixture(scope="module")
def mart(app_engine: Engine, validated_run: Path, workspace: dict[str, Path]) -> Engine:
    load_run(validated_run, app_engine, workspace["processed"])
    result = run_transform(app_engine, workspace["raw"])
    assert result.assertions["27_agent_sessions_monthly"] == 0
    assert result.assertions["26_agent_privileges"] == 0
    return app_engine


@pytest.fixture(scope="module")
def layer() -> SemanticLayer:
    return load_semantic_layer()


@pytest.fixture(scope="module")
def policy(mart: Engine, agent_engine: Engine) -> ValidatorPolicy:
    return policy_from_database(agent_engine)


def test_every_template_reconciles_with_the_approved_views(
    mart: Engine, agent_engine: Engine, layer: SemanticLayer, policy: ValidatorPolicy
) -> None:
    assert check_all(layer, mart, agent_engine, policy) == []


def test_metadata_carries_definition_caveats_and_synthetic_disclaimer(
    mart: Engine, agent_engine: Engine, layer: SemanticLayer, policy: ValidatorPolicy
) -> None:
    res = run_kpi_query("aov", "total", engine=agent_engine, layer=layer, policy=policy)
    md = res.metadata
    assert md["template_id"] == "aov.total"
    assert md["definition"]["formula"] == layer.definition("aov").formula
    assert md["kpi"]["format"]["style"] == "currency"
    assert md["time_basis"]["id"] == "order_date"
    assert md["sources"] == ["mart.agg_daily_kpis"]
    assert md["dataset"]["is_synthetic"] is True and "synthetic" in md["dataset"]["data_note"]
    assert "synthetic" in md["synthetic_data_disclaimer"].lower()
    assert {"synthetic_data", "blank_vs_zero", "multi_seller_grain"} <= {
        c["id"] for c in md["caveats"]
    }
    assert (
        md["executed_sql"].startswith("SELECT") and '"mart"."agg_daily_kpis"' in md["executed_sql"]
    )


# ------------------------------------------------------------------ NULL versus zero, windows
def test_null_and_zero_are_distinguished(
    mart: Engine, agent_engine: Engine, layer: SemanticLayer, policy: ValidatorPolicy
) -> None:
    kw = {"engine": agent_engine, "layer": layer, "policy": policy}
    with mart.connect() as conn:
        first, snap = conn.execute(
            text("SELECT window_start_date, snapshot_date FROM mart.agent_dataset_info")
        ).one()
        empty_day = conn.execute(
            text(
                "SELECT min(date_key) FROM mart.agg_daily_kpis "
                "WHERE orders_placed = 0 AND date_key >= :f AND date_key < :s"
            ),
            {"f": first, "s": snap},
        ).scalar_one()
    if empty_day is not None:  # a day without orders: sums are 0, ratios are NULL (not 0)
        p = {"period_start": empty_day, "period_end": empty_day}
        assert run_kpi_query("gmv", "total", p, **kw).records()[0]["value"] == 0
        aov = run_kpi_query("aov", "total", p, **kw)
        assert aov.records()[0]["value"] is None
        assert any("blank" in n for n in aov.metadata["notes"])
    # a filter value that does not exist: no rows, explained as 'not zero'
    res = run_kpi_query("gmv", "top_category", {"top_category": "no_such_category"}, **kw)
    assert res.records() == [] and any("not a value of zero" in n for n in res.metadata["notes"])
    # censored retention cells are NULL with a note
    ret = run_kpi_query("cohort_retention_rate", "cohort", {"months_since_first_order": 6}, **kw)
    cells = ret.records()
    assert all(r["value"] is None for r in cells if not r["is_fully_observed"])
    if any(not r["is_fully_observed"] for r in cells):
        assert any("Censored" in n for n in ret.metadata["notes"])


def test_periods_outside_the_data_are_rejected(
    mart: Engine, agent_engine: Engine, layer: SemanticLayer, policy: ValidatorPolicy
) -> None:
    kw = {"engine": agent_engine, "layer": layer, "policy": policy}
    for kpi, breakdown, p in (
        ("gmv", "total", {"period_start": "2090-01-01"}),
        ("gmv", "total", {"period_end": "2001-01-01"}),
        ("nmv", "month", {"month_from": "2090-01-01"}),
        ("seller_defect_rate", "total", {"snapshot_date": "2090-01-01"}),
    ):
        with pytest.raises(AgentError) as info:
            run_kpi_query(kpi, breakdown, p, **kw)
        assert info.value.code is ErrorCode.E_TEMPLATE_PARAM


def test_unsupported_combinations_never_reach_the_database(
    mart: Engine, agent_engine: Engine, layer: SemanticLayer, policy: ValidatorPolicy
) -> None:
    kw = {"engine": agent_engine, "layer": layer, "policy": policy}
    for kpi, breakdown, p in (
        ("aov", "seller", {}),
        ("order_count", "total", {"top_category": "electronics"}),
        ("cancellation_rate", "total", {"seller_id": 1}),
        ("session_conversion_rate", "top_category", {}),
    ):
        with pytest.raises(AgentError) as info:
            run_kpi_query(kpi, breakdown, p, **kw)
        assert info.value.code is ErrorCode.E_UNSUPPORTED


def test_templates_refuse_non_agent_credentials(mart: Engine, layer: SemanticLayer) -> None:
    with pytest.raises(AgentError) as info:
        run_template("gmv.total", engine=mart, layer=layer)
    assert info.value.code is ErrorCode.E_SECURITY


# ------------------------------------------------------------------ monthly sessions view
def _raw(engine: Engine, sql: str) -> object:
    with engine.connect() as conn:
        return conn.execute(text(sql)).all()


def _denied(engine: Engine, sql: str) -> bool:
    try:
        _raw(engine, sql)
    except DBAPIError as exc:
        return "permission denied" in str(exc.orig).lower()
    return False


def test_agent_reads_the_monthly_view_but_not_daily_sessions(
    mart: Engine, agent_engine: Engine, bi_engine: Engine
) -> None:
    assert _denied(agent_engine, "SELECT count(*) FROM mart.bi_sessions_daily")
    assert _denied(agent_engine, "SELECT count(*) FROM mart.fct_sessions")
    assert _raw(agent_engine, "SELECT count(*) FROM mart.agent_sessions_monthly")
    # mgip_bi / Power BI are unchanged
    assert _raw(bi_engine, "SELECT count(*) FROM mart.bi_sessions_daily")


def test_monthly_view_exposes_no_session_or_customer_attributes(mart: Engine) -> None:
    with mart.connect() as conn:
        cols = {
            r[0]
            for r in conn.execute(
                text(
                    "SELECT column_name FROM information_schema.columns "
                    "WHERE table_schema = 'mart' AND table_name = 'agent_sessions_monthly'"
                )
            )
        }
        dims = {
            r[0]
            for r in conn.execute(
                text("SELECT DISTINCT dimension FROM mart.agent_sessions_monthly")
            )
        }
        small = conn.execute(
            text(
                "SELECT count(*) FROM mart.agent_sessions_monthly WHERE NOT is_suppressed AND sessions < 10"
            )
        ).scalar_one()
    assert cols == SESSION_COLUMNS
    assert dims == {"channel", "device_type", "landing_page_type", "visitor_type"}
    assert small == 0


def test_monthly_view_reconciles_with_the_approved_funnel(mart: Engine) -> None:
    with mart.connect() as conn:
        mismatches = conn.execute(
            text(
                "SELECT count(*) FROM (SELECT month_start, dimension, sum(eligible_sessions) e, "
                "sum(converted_sessions) c, bool_or(is_suppressed) s FROM mart.agent_sessions_monthly "
                "GROUP BY 1, 2) a JOIN mart.v_kpi_funnel_monthly f USING (month_start) "
                "WHERE NOT a.s AND (a.e, a.c) IS DISTINCT FROM (f.eligible_sessions, f.converted_sessions)"
            )
        ).scalar_one()
    assert mismatches == 0


def test_assertion_27_detects_an_exposed_small_cell_or_partial_suppression(mart: Engine) -> None:
    tampered = {
        "small_cell": "SELECT DATE '2024-01-01' AS month_start, 'channel'::text AS dimension, "
        "'email'::text AS dimension_value, 1::bigint AS sessions, 1::bigint AS eligible_sessions, "
        "0::bigint AS converted_sessions, 0::bigint AS cart_sessions, 0::bigint AS abandoned_cart_sessions, "
        "0::bigint AS attributed_orders, false AS is_suppressed",
        "partial": "SELECT DATE '2024-01-01', 'channel'::text, 'email'::text, NULL::bigint, NULL::bigint, "
        "NULL::bigint, NULL::bigint, NULL::bigint, NULL::bigint, true "
        "UNION ALL SELECT DATE '2024-01-01', 'channel', 'direct', 50, 50, 1, 2, 1, 1, false",
    }
    for name, body in tampered.items():
        with mart.connect() as conn:
            tx = conn.begin()
            try:
                conn.execute(text("DROP VIEW mart.agent_sessions_monthly"))
                cols = ", ".join(sorted(SESSION_COLUMNS, key=SESSION_ORDER.index))
                conn.execute(text(f"CREATE VIEW mart.agent_sessions_monthly ({cols}) AS {body}"))
                assert assertion_violations(conn, ASSERTION_27, "rows") > 0, name
            finally:
                tx.rollback()
    with mart.connect() as conn:
        assert assertion_violations(conn, ASSERTION_27, "rows") == 0


def test_validator_rejects_free_sql_on_daily_sessions(
    mart: Engine, agent_engine: Engine, policy: ValidatorPolicy
) -> None:
    with pytest.raises(AgentError) as info:
        validate_sql("SELECT * FROM bi_sessions_daily", policy, max_rows=10)
    assert info.value.code is ErrorCode.E_SQL_REJECTED
