"""Phase 7E: deterministic validation of the model's intent proposals (no LLM, no database)."""

from __future__ import annotations

from typing import Any

import pytest
from pydantic import ValidationError

from mgip.agent.errors import ErrorCode
from mgip.agent.graph.intent import Clarification, Plan, Refusal, resolve
from mgip.agent.llm.schemas import IntentProposal
from tests.unit.agent.analysis_fixtures import layer

Y25 = {"start": "2025-01-01", "end": "2025-12-31"}
Y24 = {"start": "2024-01-01", "end": "2024-12-31"}


def r(**kw: Any) -> Plan | Clarification | Refusal:
    return resolve(IntentProposal.model_validate(kw), layer())


def plan(**kw: Any) -> Plan:
    out = r(**kw)
    assert isinstance(out, Plan), out
    return out


# ------------------------------------------------------------------ every intent category
def test_definition_needs_no_query() -> None:
    p = plan(intent="kpi_definition", kpi="average order value")
    assert p.kpi_id == "aov" and p.calls == ()


def test_value_with_period_maps_to_the_total_template() -> None:
    p = plan(intent="kpi_value", kpi="GMV", period=Y25)
    assert [(c.role, c.template_id, c.params) for c in p.calls] == [
        ("main", "gmv.total", {"period_start": "2025-01-01", "period_end": "2025-12-31"})
    ]


def test_value_for_one_category_uses_that_category_row() -> None:
    p = plan(intent="kpi_value", kpi="nmv", top_category="Home & Kitchen", period=Y25)
    assert p.calls[0].template_id == "nmv.by_top_category"
    assert p.calls[0].params["top_category"] == "home_kitchen"


def test_comparison_needs_two_periods() -> None:
    p = plan(intent="compare_periods", kpi="take rate", period=Y25, comparison_period=Y24)
    assert [c.role for c in p.calls] == ["main", "previous"]
    assert p.calls[1].params == {"period_start": "2024-01-01", "period_end": "2024-12-31"}
    assert isinstance(r(intent="compare_periods", kpi="gmv", period=Y25), Clarification)


def test_trend_uses_the_monthly_cohort_or_snapshot_series() -> None:
    assert plan(intent="trend", kpi="gmv", grain="quarter", period=Y25).calls[0].params == {
        "month_from": "2025-01-01", "month_to": "2025-12-01"}  # fmt: skip
    assert (
        plan(intent="trend", kpi="cohort retention").calls[0].template_id
        == "cohort_retention_rate.by_cohort"
    )
    assert (
        plan(intent="trend", kpi="seller defect rate").calls[0].template_id
        == "seller_defect_rate.trend"
    )
    t = plan(intent="trend", kpi="conversion rate", session_dimension="device_type")
    assert t.calls[0].template_id == "session_conversion_rate.by_session_dimension_monthly"


def test_ranking_sets_sort_limit_and_bounds() -> None:
    p = plan(intent="ranking", kpi="return rate", breakdown="seller", order="bottom", n=5)
    assert p.calls[0].template_id == "return_rate.by_seller"
    assert p.calls[0].params["sort"] == "lowest" and p.calls[0].params["limit"] == 10
    assert (p.order, p.n) == ("bottom", 5)
    for n in (0, 101):
        out = r(intent="ranking", kpi="gmv", breakdown="top_category", n=n)
        assert isinstance(out, Refusal) and out.code is ErrorCode.E_TEMPLATE_PARAM


def test_contribution_and_explain_change_by_seller_fetch_totals() -> None:
    c = plan(intent="contribution", kpi="gmv", breakdown="seller", period=Y25)
    assert [x.role for x in c.calls] == ["main", "total_current"]
    e = plan(
        intent="explain_change",
        kpi="net revenue",
        breakdown="seller",
        period=Y25,
        comparison_period=Y24,
    )
    assert [x.role for x in e.calls] == ["main", "previous", "total_current", "total_previous"]
    assert e.calls[3].params == {"period_start": "2024-01-01", "period_end": "2024-12-31"}


def test_breakdowns_need_a_dimension_and_session_dimensions_need_a_name() -> None:
    assert isinstance(r(intent="ranking", kpi="gmv"), Clarification)
    out = r(intent="contribution", kpi="cvr", breakdown="session_dimension")
    assert isinstance(out, Clarification) and "channel" in out.message
    ok = plan(
        intent="contribution", kpi="cvr", breakdown="session_dimension", session_dimension="channel"
    )
    assert ok.calls[0].params["dimension"] == "channel"


# ------------------------------------------------------------------ KPI names
@pytest.mark.parametrize(
    "text", ["revenue", "sales", "retention", "delivery", "margin", "conversion"]
)
def test_ambiguous_kpi_words_ask_for_clarification(text: str) -> None:
    out = r(intent="kpi_value", kpi=text)
    assert isinstance(out, Clarification) and "Which one?" in out.message


@pytest.mark.parametrize(
    "text", ["profit", "EBITDA", "customer lifetime revenue forecast", "x'; DROP TABLE t;--"]
)
def test_unknown_kpis_are_refused_never_guessed(text: str) -> None:
    out = r(intent="kpi_value", kpi=text)
    assert isinstance(out, Refusal) and out.code is ErrorCode.E_SCOPE
    assert "{" not in out.reason and "<" not in out.reason


def test_missing_kpi_and_explicit_clarify_and_unsupported() -> None:
    assert isinstance(r(intent="kpi_value"), Clarification)
    assert isinstance(r(intent="clarify"), Clarification)
    out = r(intent="unsupported", unsupported_reason="forecast next year")
    assert isinstance(out, Refusal) and out.code is ErrorCode.E_SCOPE


# ------------------------------------------------------------------ never substitute, always validate
@pytest.mark.parametrize(
    ("kw", "fragment"),
    [
        ({"intent": "ranking", "kpi": "aov", "breakdown": "seller"}, "order-level KPI"),
        (
            {"intent": "contribution", "kpi": "orders", "breakdown": "top_category"},
            "order-level KPI",
        ),
        (
            {"intent": "ranking", "kpi": "on-time delivery rate", "breakdown": "top_category"},
            "several categories",
        ),
        ({"intent": "ranking", "kpi": "cvr", "breakdown": "seller"}, "not attributable"),
        ({"intent": "ranking", "kpi": "repeat rate", "breakdown": "seller"}, "acquisition cohort"),
        ({"intent": "kpi_value", "kpi": "gmv", "seller_id": 5}, "does not accept"),
    ],
)
def test_unsupported_dimensions_are_refused_with_the_catalog_reason(
    kw: dict[str, Any], fragment: str
) -> None:
    out = r(**kw)
    assert isinstance(out, Refusal) and fragment in out.reason


def test_single_values_need_a_selectable_dimension() -> None:
    out = r(intent="kpi_value", kpi="on_time_delivery_rate", breakdown="carrier")
    assert isinstance(out, Refusal) and "cannot be selected" in out.reason
    assert isinstance(r(intent="kpi_value", kpi="nmv", breakdown="top_category"), Clarification)


@pytest.mark.parametrize(
    "kw",
    [
        {
            "intent": "kpi_value",
            "kpi": "gmv",
            "period": {"start": "2025-13-01", "end": "2025-12-31"},
        },
        {
            "intent": "kpi_value",
            "kpi": "gmv",
            "period": {"start": "2025-06-01", "end": "2025-01-01"},
        },
        {"intent": "kpi_value", "kpi": "gmv", "top_category": "electronics'; DROP TABLE x;--"},
        {"intent": "kpi_value", "kpi": "nmv", "top_category": "core.orders"},
        {"intent": "kpi_value", "kpi": "cohort retention", "months_since_first_order": 0},
    ],
)
def test_invalid_periods_and_filters_are_refused(kw: dict[str, Any]) -> None:
    out = r(**kw)
    assert isinstance(out, Refusal) and out.code in (
        ErrorCode.E_TEMPLATE_PARAM,
        ErrorCode.E_UNSUPPORTED,
    )


def test_snapshot_kpis_need_a_month_start() -> None:
    out = r(
        intent="kpi_value",
        kpi="seller defect rate",
        period={"start": "2025-06-15", "end": "2025-06-30"},
    )
    assert isinstance(out, Clarification) and "snapshot" in out.message
    ok = plan(intent="kpi_value", kpi="seller defect rate", snapshot_date="2025-06-01")
    assert ok.calls[0].params == {"snapshot_date": "2025-06-01"}


def test_proposals_cannot_carry_sql_tables_or_columns() -> None:
    for extra in ({"sql": "SELECT 1"}, {"table": "core.orders"}, {"columns": ["customer_id"]}):
        with pytest.raises(ValidationError):
            IntentProposal.model_validate({"intent": "kpi_value", "kpi": "gmv", **extra})
    p = plan(intent="ranking", kpi="gmv", breakdown="seller")
    assert all(c.template_id in layer().templates for c in p.calls)
