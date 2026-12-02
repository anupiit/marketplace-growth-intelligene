"""Phase 7D on the MAIN database (FULL): analysis, decomposition, verification and composition on the
Phase 7C templates (run as mgip_agent through the 7B executor), checked against independent oracles
read from the approved aggregates with the owner role. Run after `mgip transform`:

    pytest -m dataset tests/integration/test_agent_analysis_dataset.py
"""

from __future__ import annotations

from decimal import Decimal, localcontext
from typing import Any

import pytest
from sqlalchemy import Engine, text

from mgip.agent.analysis import ops
from mgip.agent.analysis.decomposition import explain_change
from mgip.agent.analysis.evidence import PRECISION, AnalysisError, EvidenceBundle
from mgip.agent.compose import compose
from mgip.agent.semantic.catalog import SemanticLayer, load_semantic_layer
from mgip.agent.semantic.service import TemplateResult, run_kpi_query
from mgip.agent.sql.policy import ValidatorPolicy, policy_from_database
from mgip.agent.verify import Draft
from mgip.db.engine import get_engine

pytestmark = pytest.mark.dataset

Y25 = {"period_start": "2025-01-01", "period_end": "2025-12-31"}
Y24 = {"period_start": "2024-01-01", "period_end": "2024-12-31"}
TOL = Decimal("1e-12")  # PostgreSQL NUMERIC division keeps ~20 significant digits


@pytest.fixture(scope="module")
def env() -> tuple[SemanticLayer, Engine, Engine, ValidatorPolicy]:
    app = get_engine("app")
    with app.connect() as conn:
        if (
            conn.execute(text("SELECT to_regclass('mart.agent_sessions_monthly')")).scalar_one()
            is None
        ):
            pytest.skip("mart not built in the main database (run `mgip transform`)")
    agent = get_engine("agent")
    return load_semantic_layer(), app, agent, policy_from_database(agent)


def q(env: Any, kpi: str, breakdown: str = "total", **params: Any) -> TemplateResult:
    layer, _, agent, policy = env
    return run_kpi_query(kpi, breakdown, params, engine=agent, layer=layer, policy=policy)


def fresh(env: Any) -> EvidenceBundle:
    return EvidenceBundle(env[0].catalog.synthetic_data_disclaimer)


def oracle(env: Any, sql: str, **p: Any) -> list[Any]:
    with env[1].connect() as conn:
        return list(conn.execute(text(sql), p).all())


def check(answer_bundle: EvidenceBundle) -> None:
    for style in ("concise", "detailed"):
        a = compose(answer_bundle, style)  # type: ignore[arg-type]
        assert a.verification.ok and not a.used_fallback, a.verification.violations
        assert a.disclaimer in a.to_markdown()


def test_period_comparison_matches_the_daily_aggregate(env: Any) -> None:
    b = fresh(env)
    cur = ops.kpi_value(q(env, "gmv", **Y25), b)
    prev = ops.kpi_value(q(env, "gmv", **Y24), b)
    b.findings.clear()
    comp = ops.compare(cur, prev, b)
    (g25, g24), = oracle(env, "SELECT sum(gmv) FILTER (WHERE date_key BETWEEN '2025-01-01' AND '2025-12-31'), "
                              "sum(gmv) FILTER (WHERE date_key BETWEEN '2024-01-01' AND '2024-12-31') "
                              "FROM mart.agg_daily_kpis")  # fmt: skip
    assert cur.value == g25 and prev.value == g24
    assert comp.absolute.value == g25 - g24
    with localcontext(PRECISION):
        assert comp.relative.value == (g25 - g24) / g24
    check(b)


def test_quarterly_pooled_trend_matches_an_independent_quarter_query(env: Any) -> None:
    b = fresh(env)
    t = ops.trend(
        q(env, "take_rate", "month", month_from="2024-01-01", month_to="2025-12-01"), b, "quarter"
    )
    rows = oracle(env, "SELECT extract(year FROM date_key)::int, extract(quarter FROM date_key)::int, "
                       "sum(net_revenue), sum(nmv) FROM mart.agg_daily_kpis "
                       "WHERE date_key BETWEEN '2024-01-01' AND '2025-12-31' GROUP BY 1, 2 ORDER BY 1, 2")  # fmt: skip
    assert len(t.points) == len(rows) == 8 and not t.missing
    with localcontext(PRECISION):
        for p, (y, qq, num, den) in zip(t.points, rows, strict=True):
            assert p.period and p.period.label == f"{y}-Q{qq}"
            assert p.numerator == num and p.denominator == den and p.value == num / den
    check(b)


def test_monthly_trend_points_are_the_approved_monthly_values(env: Any) -> None:
    b = fresh(env)
    t = ops.trend(q(env, "cancellation_rate", "month"), b)
    approved = oracle(
        env, "SELECT month_start, cancellation_rate FROM mart.v_kpi_cancellation_monthly ORDER BY 1"
    )
    assert [p.value for p in t.points] == [r[1] for r in approved]
    assert sum(t.counts[d].value for d in t.counts) == len(t.points) - 1  # type: ignore[misc]
    check(b)


def test_seller_ranking_matches_the_seller_aggregate(env: Any) -> None:
    b = fresh(env)
    ranked = ops.rank(q(env, "nmv", "seller", limit=20, **Y25), b, 5)
    top = oracle(env, "SELECT seller_id, sum(nmv) FROM mart.agg_seller_monthly "
                      "WHERE month_start BETWEEN '2025-01-01' AND '2025-12-01' GROUP BY 1 "
                      "ORDER BY 2 DESC, 1 LIMIT 5")  # fmt: skip
    assert [e.value for e in ranked] == [v for _, v in top]
    assert [
        e.subject_label.endswith(f"(seller {s})") for e, (s, _) in zip(ranked, top, strict=True)
    ]
    with pytest.raises(AnalysisError, match="lowest"):
        ops.rank(q(env, "nmv", "seller", limit=20, **Y25), fresh(env), 5, "bottom")
    check(b)


def test_category_contribution_is_complete_and_exact(env: Any) -> None:
    b = fresh(env)
    total = ops.kpi_value(q(env, "nmv", **Y25), b)
    contrib = ops.contribution(q(env, "nmv", "top_category", **Y25), b, total=total)
    assert sum(c.part.value for c in contrib) == total.value  # type: ignore[misc]
    assert "reconciliation_difference" not in contrib[0].share.quality
    assert abs(contrib[-1].cumulative.value - 1) < Decimal("1e-45")  # type: ignore[operator]
    ret = ops.contribution(q(env, "return_rate", "top_category", **Y25), b, "numerator")
    with localcontext(PRECISION):  # sum the shares at the analysis precision
        assert abs(sum(c.share.value for c in ret) - 1) < Decimal("1e-45")  # type: ignore[misc]
    check(b)


def test_revenue_change_by_category_reconciles_with_the_totals(env: Any) -> None:
    b = fresh(env)
    t25, t24 = ops.kpi_value(q(env, "gmv", **Y25), b), ops.kpi_value(q(env, "gmv", **Y24), b)
    b.findings.clear()
    d = explain_change(q(env, "gmv", "top_category", **Y25), q(env, "gmv", "top_category", **Y24), b,
                       current_total=t25, previous_total=t24)  # fmt: skip
    assert d.total_change.value == t25.value - t24.value  # type: ignore[operator]
    assert sum(s.change.value for s in d.segments) == d.total_change.value  # type: ignore[misc]
    assert d.reconciliation_difference == 0 and not d.total_change.quality
    check(b)


def test_revenue_change_by_seller_on_a_partial_list_reconciles_through_all_other_sellers(
    env: Any,
) -> None:
    b = fresh(env)
    t25 = ops.kpi_value(q(env, "net_revenue", **Y25), b)
    t24 = ops.kpi_value(q(env, "net_revenue", **Y24), b)
    b.findings.clear()
    d = explain_change(q(env, "net_revenue", "seller", limit=100, **Y25),
                       q(env, "net_revenue", "seller", limit=100, **Y24), b,
                       current_total=t25, previous_total=t24, top=10)  # fmt: skip
    assert d.residual is not None and d.residual.subject_label == "all other sellers"
    parts = sum(s.change.value for s in d.segments) + d.residual.value  # type: ignore[misc,operator]
    assert parts == t25.value - t24.value and d.reconciliation_difference == 0  # type: ignore[operator]
    check(b)


def test_cancellation_change_by_reason_reconciles_with_the_rate(env: Any) -> None:
    b = fresh(env)
    c25 = ops.kpi_value(q(env, "cancellation_rate", **Y25), b)
    c24 = ops.kpi_value(q(env, "cancellation_rate", **Y24), b)
    b.findings.clear()
    d = explain_change(q(env, "cancellation_rate", "cancellation_reason", **Y25),
                       q(env, "cancellation_rate", "cancellation_reason", **Y24), b)  # fmt: skip
    assert abs(d.total_change.value - (c25.value - c24.value)) < TOL  # type: ignore[operator]
    assert abs(d.reconciliation_difference) < Decimal("1e-40")
    check(b)


def test_delivery_change_by_carrier_rate_mix_is_exact(env: Any) -> None:
    b = fresh(env)
    o25 = ops.kpi_value(q(env, "on_time_delivery_rate", **Y25), b)
    o24 = ops.kpi_value(q(env, "on_time_delivery_rate", **Y24), b)
    b.findings.clear()
    d = explain_change(q(env, "on_time_delivery_rate", "carrier", **Y25),
                       q(env, "on_time_delivery_rate", "carrier", **Y24), b,
                       current_total=o25, previous_total=o24)  # fmt: skip
    assert d.method == "rate_mix" and not d.total_change.quality  # carriers cover every shipment
    assert abs(d.current_value.value - o25.value) < TOL  # type: ignore[operator]
    assert abs(d.previous_value.value - o24.value) < TOL  # type: ignore[operator]
    assert abs(d.reconciliation_difference) < Decimal("1e-40")
    with localcontext(PRECISION):
        for s in d.segments:
            assert s.change.value == s.mix.value + s.rate.value  # type: ignore[operator,union-attr]
    check(b)


def test_session_dimension_contribution_and_null_safety(env: Any) -> None:
    b = fresh(env)
    c = ops.contribution(q(env, "session_conversion_rate", "session_dimension", dimension="device_type"),
                         b, "denominator")  # fmt: skip
    total = ops.kpi_value(q(env, "session_conversion_rate"), fresh(env))
    assert sum(x.part.value for x in c) == total.denominator  # type: ignore[misc]
    check(b)


def test_an_invented_number_falls_back_to_the_verified_answer(env: Any) -> None:
    b = fresh(env)
    cur = ops.kpi_value(q(env, "aov", **Y25), b)
    bad = Draft(f"AOV was {{{{{cur.id}}}}}, up 12.5% because of larger baskets.", (),
                tuple(sorted(b.required_caveats())), b.disclaimer)  # fmt: skip
    a = compose(b, "concise", bad)
    assert a.used_fallback and a.verification.ok
    assert {v.split()[0] for v in a.rejected_draft_violations} >= {"V03", "V10"}
    assert "12.5%" not in a.to_markdown() and "because" not in a.to_markdown()
