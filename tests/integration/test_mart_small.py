"""Mart on a generated small run: parity with the Python reference, attribution, aggregates,
idempotency, rollback, permissions and the quality command."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sqlalchemy import Engine, text
from sqlalchemy.exc import DBAPIError

from mgip.analytics import attribution as attr
from mgip.analytics import kpi_reference as kref
from mgip.exceptions import PipelineError
from mgip.pipeline.loader import load_run
from mgip.pipeline.quality import run_quality
from mgip.pipeline.transform import run_transform
from tests.integration.mart_helpers import kpi_mismatches, mart_digest, ref_params

pytestmark = pytest.mark.integration


@pytest.fixture(scope="module")
def small_mart(app_engine: Engine, validated_run: Path, workspace: dict[str, Path]) -> Engine:
    load_run(validated_run, app_engine, workspace["processed"])
    result = run_transform(app_engine, workspace["raw"])
    assert all(v == 0 for v in result.assertions.values()) and len(result.assertions) == 23
    return app_engine


def frame(engine: Engine, sql: str) -> pd.DataFrame:
    with engine.connect() as conn:
        return pd.read_sql(text(sql), conn, coerce_float=False)


def test_all_17_kpis_match_reference(small_mart: Engine) -> None:
    assert kpi_mismatches(small_mart) == []


def test_attribution_parity_per_order_and_session(small_mart: Engine) -> None:
    core = kref.load_core(small_mart)
    rules = ref_params(small_mart).catalog.conversion_attribution
    ref_orders = attr.attribute_orders(core["sessions"], core["orders"], rules).sort_values(
        "order_id"
    )
    sql_orders = frame(
        small_mart, "SELECT order_id, attribution_reason FROM mart.fct_orders ORDER BY order_id"
    )
    assert ref_orders["reason"].tolist() == sql_orders["attribution_reason"].tolist()
    assert set(sql_orders["attribution_reason"]) >= {
        "attributed",
        "no_session",
        "outside_window",
        "customer_mismatch",
    }

    ref_s = (
        attr.session_conversions(
            core["sessions"], attr.attribute_orders(core["sessions"], core["orders"], rules), rules
        )
        .sort_values("session_id")
        .reset_index(drop=True)
    )
    sql_s = frame(
        small_mart,
        "SELECT session_id, is_eligible, is_converted, attributed_order_count, "
        "resolved_customer_id FROM mart.fct_sessions ORDER BY session_id",
    )
    assert (ref_s["session_id"].to_numpy() == sql_s["session_id"].to_numpy()).all()
    for col in ("is_eligible", "is_converted", "attributed_order_count"):
        assert (ref_s[col].to_numpy() == sql_s[col].to_numpy()).all(), col
    ref_res = pd.Series(ref_s["resolved_customer_id"]).astype("Int64")
    sql_res = sql_s["resolved_customer_id"].astype("Int64")
    assert ref_res.equals(sql_res)
    assert (sql_s["attributed_order_count"] > 1).any()  # multi-order sessions exist and count once


def test_cohorts_match_reference(small_mart: Engine) -> None:
    ref = kref.compute_cohorts(kref.load_core(small_mart), ref_params(small_mart))
    sql = frame(
        small_mart,
        "SELECT cohort_month, months_since_first_order, cohort_size, is_fully_observed, "
        "active_customers, retention_rate FROM mart.agg_customer_cohorts "
        "ORDER BY cohort_month, months_since_first_order",
    )
    assert len(ref) == len(sql)
    assert ref["cohort_size"].tolist() == sql["cohort_size"].tolist()
    assert ref["is_fully_observed"].tolist() == sql["is_fully_observed"].tolist()
    assert [None if pd.isna(x) else int(x) for x in ref["active_customers"]] == [
        None if pd.isna(x) else int(x) for x in sql["active_customers"]
    ]
    assert (~sql["is_fully_observed"]).any(), "the triangle must contain censored cells"
    assert sql.loc[~sql["is_fully_observed"], "retention_rate"].isna().all()


def test_risk_tiers_match_reference(small_mart: Engine) -> None:
    ref = kref.compute_risk_tiers(kref.load_core(small_mart), ref_params(small_mart))
    sql = frame(
        small_mart,
        "SELECT seller_id, snapshot_date, lines, defect_lines, risk_tier, breached_high, "
        "breached_medium FROM mart.seller_risk_rule_tiers ORDER BY snapshot_date, seller_id",
    )
    ref = ref.sort_values(["snapshot_date", "seller_id"]).reset_index(drop=True)
    assert len(ref) == len(sql) > 0
    for col in ("seller_id", "lines", "defect_lines", "risk_tier"):
        assert ref[col].tolist() == sql[col].tolist(), col
    assert [sorted(x) for x in ref["breached_high"]] == [sorted(x) for x in sql["breached_high"]]
    assert "insufficient_data" in set(sql["risk_tier"])


def test_seller_monthly_recomputed_from_lines(small_mart: Engine) -> None:
    lines = frame(
        small_mart,
        "SELECT seller_id, order_month, gross_value, is_defect FROM mart.fct_order_items",
    )
    agg = frame(
        small_mart,
        "SELECT seller_id, month_start, lines, gmv, defect_lines, seller_defect_rate, "
        "is_defect_mature FROM mart.agg_seller_monthly",
    )
    g = (
        lines.groupby(["seller_id", "order_month"])
        .agg(lines=("is_defect", "size"), defects=("is_defect", "sum"), gmv=("gross_value", "sum"))
        .reset_index()
    )
    m = agg.merge(
        g, left_on=["seller_id", "month_start"], right_on=["seller_id", "order_month"], how="left"
    )
    m = m.fillna({"lines_y": 0, "defects": 0})
    assert (m["lines_x"] == m["lines_y"]).all() and (m["defect_lines"] == m["defects"]).all()
    assert (m.loc[m["lines_x"] < 20, "seller_defect_rate"].isna()).all()  # min-volume rule


def test_daily_ratios_are_not_summed(small_mart: Engine) -> None:
    d = frame(
        small_mart,
        "SELECT converted_sessions, eligible_sessions, session_conversion_rate FROM mart.agg_daily_kpis",
    )
    pooled = d["converted_sessions"].sum() / d["eligible_sessions"].sum()
    mean_of_rates = d["session_conversion_rate"].dropna().astype(float).mean()
    s = frame(
        small_mart, "SELECT value FROM mart.v_kpi_summary WHERE kpi_id = 'session_conversion_rate'"
    )
    assert abs(float(s["value"][0]) - pooled) < 1e-12
    assert abs(mean_of_rates - pooled) > 1e-6  # averaging daily rates would have been wrong
    rows = d.dropna()
    assert np.allclose(
        rows["session_conversion_rate"].astype(float),
        rows["converted_sessions"] / rows["eligible_sessions"],
    )


def test_fanout_guards(small_mart: Engine) -> None:
    with small_mart.connect() as conn:
        multi = conn.execute(
            text("SELECT count(*) FROM mart.fct_orders WHERE seller_count > 1")
        ).scalar_one()
        naive = conn.execute(
            text(
                "SELECT sum(o.gmv) FROM mart.fct_orders o JOIN mart.fct_order_items i USING (order_id)"
            )
        ).scalar_one()
        correct = conn.execute(text("SELECT sum(gmv) FROM mart.fct_orders")).scalar_one()
        core_gmv = conn.execute(
            text("SELECT sum(quantity * unit_price) FROM core.order_items")
        ).scalar_one()
    assert multi > 0
    assert naive > correct  # joining order-level money to lines multiplies it
    assert correct == core_gmv


def test_transform_is_idempotent(small_mart: Engine, workspace: dict[str, Path]) -> None:
    before = mart_digest(small_mart)
    run_transform(small_mart, workspace["raw"])
    assert mart_digest(small_mart) == before


@pytest.mark.parametrize(
    "bad_sql",
    [
        "SELECT * FROM mart.table_that_does_not_exist;",
        "UPDATE mart.agg_daily_kpis SET gmv = gmv + 1 WHERE date_key = (SELECT min(date_key) FROM mart.agg_daily_kpis);",
    ],
    ids=["sql_error", "assertion_failure"],
)
def test_failed_transform_rolls_back(
    small_mart: Engine, workspace: dict[str, Path], tmp_path: Path, bad_sql: str
) -> None:
    before = mart_digest(small_mart)
    bad = tmp_path / "99_bad.sql"
    bad.write_text(bad_sql, encoding="utf-8")
    with pytest.raises(PipelineError):
        run_transform(small_mart, workspace["raw"], extra_sql_files=[bad])
    assert mart_digest(small_mart) == before  # previous mart fully intact
    with small_mart.connect() as conn:
        status, err = conn.execute(
            text(
                "SELECT status, error_message FROM ops.pipeline_runs WHERE command = 'transform' "
                "ORDER BY pipeline_run_id DESC LIMIT 1"
            )
        ).one()
    assert status == "failed" and err


@pytest.mark.parametrize("role", ["bi", "agent"])
def test_consumers_read_mart_only(
    small_mart: Engine, role: str, request: pytest.FixtureRequest
) -> None:
    engine: Engine = request.getfixturevalue(f"{role}_engine")
    with engine.connect() as conn:
        assert conn.execute(text("SELECT count(*) FROM mart.v_kpi_summary")).scalar_one() == 17
        assert conn.execute(text("SELECT count(*) FROM mart.fct_orders")).scalar_one() > 0
    for sql in (
        "UPDATE mart.fct_orders SET gmv = 0",
        "DELETE FROM mart.agg_daily_kpis",
        "SELECT count(*) FROM core.orders",
        "CREATE VIEW mart.v_x AS SELECT 1",
    ):
        with pytest.raises(DBAPIError), engine.begin() as conn:
            conn.execute(text(sql))


def test_quality_command_passes_and_detects_failure(
    small_mart: Engine, workspace: dict[str, Path]
) -> None:
    ok = run_quality(small_mart)
    assert ok.passed and len(ok.results) == 9 + 23
    # A corruption every CHECK constraint allows, but the daily-vs-summary reconciliation catches
    with small_mart.begin() as conn:
        conn.execute(
            text(
                "UPDATE mart.agg_daily_kpis SET gmv = gmv + 1 "
                "WHERE date_key = (SELECT min(date_key) FROM mart.agg_daily_kpis)"
            )
        )
    try:
        bad = run_quality(small_mart)
        assert not bad.passed
        assert [r["name"] for r in bad.failed] == ["13_daily_reconciles_to_summary"]
    finally:
        run_transform(small_mart, workspace["raw"])  # restore a correct mart
    assert run_quality(small_mart).passed


# ---------------------------------------------------------------- Phase 4 audit: definitions
def test_out_of_stock_charged_only_with_evidence(small_mart: Engine) -> None:
    with small_mart.connect() as conn:
        rows = conn.execute(
            text(
                "SELECT o.seller_count > 1 AS multi, count(*) AS lines, "
                "count(*) FILTER (WHERE i.is_seller_fault_cancellation) AS charged, "
                "count(*) FILTER (WHERE i.is_unattributed_fault_cancellation) AS unattributed "
                "FROM mart.fct_order_items i JOIN mart.fct_orders o USING (order_id) "
                "WHERE o.is_seller_fault_cancellation GROUP BY 1 ORDER BY 1"
            )
        ).all()
    by = {r.multi: r for r in rows}
    assert by[False].charged == by[False].lines and by[False].unattributed == 0
    assert by[True].charged == 0 and by[True].unattributed == by[True].lines > 0


def test_handling_clock_starts_when_shippable(small_mart: Engine) -> None:
    lines = frame(
        small_mart,
        "SELECT i.order_item_id, i.order_ts, i.shipped_ts, i.cancelled_ts, i.is_late_handling, "
        "p.payment_method, p.paid_ts FROM mart.fct_order_items i "
        "LEFT JOIN core.payments p ON p.order_id = i.order_id AND p.payment_status <> 'failed'",
    )
    snap = frame(small_mart, "SELECT snapshot_ts FROM mart.kpi_params")["snapshot_ts"][0]
    start = lines["paid_ts"].where(lines["payment_method"] != "cash_on_delivery", lines["order_ts"])
    deadline = start + pd.Timedelta(days=2)
    expected = deadline.notna() & (
        (lines["shipped_ts"].notna() & (lines["shipped_ts"] > deadline))
        | (lines["shipped_ts"].isna() & (deadline <= lines["cancelled_ts"].fillna(snap)))
    )
    assert (expected == lines["is_late_handling"]).all()
    assert not lines.loc[
        lines["paid_ts"].isna() & (lines["payment_method"] != "cash_on_delivery"),
        "is_late_handling",
    ].any()  # unpaid orders carry no handling obligation


def test_commission_rate_is_static_per_category(small_mart: Engine) -> None:
    with small_mart.connect() as conn:
        n, names = conn.execute(
            text("SELECT count(*), count(DISTINCT category_name) FROM core.categories")
        ).one()
        diff = conn.execute(
            text(
                "SELECT count(*) FROM mart.fct_order_items i JOIN mart.dim_product p "
                "USING (product_id) WHERE i.commission_rate <> p.commission_rate"
            )
        ).scalar_one()
        history = conn.execute(
            text(
                "SELECT count(*) FROM information_schema.columns WHERE table_schema = 'core' "
                "AND table_name = 'categories' AND column_name ~ '(valid|effective)'"
            )
        ).scalar_one()
    assert n == names and diff == 0 and history == 0  # one rate per category, no history to version


def test_summary_pools_ratios_instead_of_averaging(small_mart: Engine) -> None:
    s = {
        r["kpi_id"]: r
        for r in frame(small_mart, "SELECT * FROM mart.v_kpi_summary").to_dict("records")
    }
    tiers = frame(
        small_mart,
        "SELECT lines, defect_lines, seller_defect_rate, risk_tier FROM mart.seller_risk_rule_tiers "
        "WHERE snapshot_date = (SELECT snapshot_date FROM mart.kpi_params)",
    )
    ok = tiers[tiers["risk_tier"] != "insufficient_data"]
    pooled = ok["defect_lines"].sum() / ok["lines"].sum()
    assert abs(float(s["seller_defect_rate"]["value"]) - pooled) < 1e-12
    if len(ok) > 1:
        assert abs(float(ok["seller_defect_rate"].astype(float).mean()) - pooled) > 1e-9
    m1 = frame(
        small_mart,
        "SELECT cohort_size, active_customers, cohort_retention_rate FROM mart.v_kpi_cohort_retention "
        "WHERE months_since_first_order = 1 AND is_fully_observed",
    )
    assert (
        abs(
            float(s["cohort_retention_rate"]["value"])
            - m1["active_customers"].sum() / m1["cohort_size"].sum()
        )
        < 1e-12
    )
    v = frame(small_mart, "SELECT net_revenue, nmv FROM mart.v_kpi_value_monthly")
    assert (
        abs(float(s["take_rate"]["value"]) - float(v["net_revenue"].sum() / v["nmv"].sum())) < 1e-12
    )
    f = frame(
        small_mart, "SELECT converted_sessions, eligible_sessions FROM mart.v_kpi_funnel_monthly"
    )
    assert (
        abs(
            float(s["session_conversion_rate"]["value"])
            - f["converted_sessions"].sum() / f["eligible_sessions"].sum()
        )
        < 1e-12
    )
    r = frame(
        small_mart,
        "SELECT returned_lines, return_eligible_lines FROM mart.v_kpi_return_rate_monthly",
    )
    assert (
        abs(
            float(s["return_rate"]["value"])
            - r["returned_lines"].sum() / r["return_eligible_lines"].sum()
        )
        < 1e-12
    )
