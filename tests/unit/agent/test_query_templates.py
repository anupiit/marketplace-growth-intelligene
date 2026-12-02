"""Phase 7C: template parameters, rendering and unsupported combinations (no database)."""

from __future__ import annotations

from datetime import date, datetime

import pytest
import sqlglot
from sqlglot import exp

from mgip.agent.errors import AgentError, ErrorCode
from mgip.agent.semantic.catalog import SemanticLayer, load_semantic_layer
from mgip.agent.semantic.templates import PARAMS, bind_params, render
from mgip.agent.sql.policy import load_allowlist


@pytest.fixture(scope="module")
def layer() -> SemanticLayer:
    return load_semantic_layer()


def test_every_kpi_has_total_and_the_template_count(layer: SemanticLayer) -> None:
    assert len(layer.templates) == 59
    for kpi_id in layer.kpi_ids:
        assert layer.select_template(kpi_id, "total").breakdown == "total"


def test_every_template_renders_to_one_safe_select(layer: SemanticLayer) -> None:
    allowed = set(load_allowlist().objects)
    for t in layer.templates.values():
        raw = {p: "channel" for p in t.required}  # the only required param is `dimension`
        sql = render(t, bind_params(t, raw))
        trees = sqlglot.parse(sql, dialect="postgres")
        assert len(trees) == 1 and isinstance(trees[0], exp.Select), t.id
        tree = trees[0]
        assert not list(tree.find_all(exp.Placeholder)), t.id
        ctes = {c.alias_or_name for c in tree.find_all(exp.CTE)}
        tables = {x.name for x in tree.find_all(exp.Table)} - ctes
        assert tables <= allowed, (t.id, tables - allowed)
        assert not any(x.args.get("db") for x in tree.find_all(exp.Table)), t.id
        names = {s.alias_or_name for s in tree.selects}
        assert {"numerator", "denominator", "value"} <= names, t.id
        assert set(t.key_columns) <= names, t.id


def test_defaults_and_typed_literals(layer: SemanticLayer) -> None:
    t = layer.templates["gmv.by_seller"]
    v = bind_params(t, {"period_start": "2024-01-01", "period_end": date(2024, 12, 31)})
    assert v == {
        "period_start": date(2024, 1, 1),
        "period_end": date(2024, 12, 31),
        "top_category": None,
        "limit": 10,
        "sort": "highest",
    }
    sql = render(t, v)
    assert "CAST('2024-01-01' AS DATE)" in sql and "CAST(NULL AS TEXT)" in sql
    assert "LIMIT 10" in sql
    r = layer.templates["take_rate.by_seller"]
    assert bind_params(r, {})["min_population"] == 20  # the approved 20-line minimum


@pytest.mark.parametrize(
    ("template_id", "params", "code"),
    [
        ("gmv.total", {"nope": 1}, ErrorCode.E_TEMPLATE_PARAM),  # unknown name
        ("gmv.total", {"seller_id": 5}, ErrorCode.E_UNSUPPORTED),  # known, not accepted here
        ("gmv.total", {"period_start": "2024-13-01"}, ErrorCode.E_TEMPLATE_PARAM),
        ("gmv.total", {"period_start": datetime(2024, 1, 1)}, ErrorCode.E_TEMPLATE_PARAM),
        ("gmv.total", {"period_start": 20240101}, ErrorCode.E_TEMPLATE_PARAM),
        ("gmv.total", {"period_start": "2024-06-01", "period_end": "2024-01-01"},
         ErrorCode.E_TEMPLATE_PARAM),
        ("gmv.total", {"period_start": "1999-12-31"}, ErrorCode.E_TEMPLATE_PARAM),
        ("gmv.monthly", {"month_from": "2024-01-15"}, ErrorCode.E_TEMPLATE_PARAM),
        ("gmv.by_seller", {"limit": 0}, ErrorCode.E_TEMPLATE_PARAM),
        ("gmv.by_seller", {"limit": 101}, ErrorCode.E_TEMPLATE_PARAM),
        ("gmv.by_seller", {"limit": True}, ErrorCode.E_TEMPLATE_PARAM),
        ("gmv.by_seller", {"limit": "10"}, ErrorCode.E_TEMPLATE_PARAM),
        ("gmv.by_seller", {"sort": "random"}, ErrorCode.E_TEMPLATE_PARAM),
        ("gmv.by_seller", {"top_category": "Electronics"}, ErrorCode.E_TEMPLATE_PARAM),
        ("gmv.by_seller", {"top_category": "x'; DROP TABLE t; --"}, ErrorCode.E_TEMPLATE_PARAM),
        ("gmv.by_seller", {"top_category": "a" * 65}, ErrorCode.E_TEMPLATE_PARAM),
        ("return_rate.by_seller", {"min_population": 19}, ErrorCode.E_TEMPLATE_PARAM),
        ("gmv.by_top_category", {"seller_id": 0}, ErrorCode.E_TEMPLATE_PARAM),
        ("cohort_retention_rate.total", {"months_since_first_order": 0},
         ErrorCode.E_TEMPLATE_PARAM),
        ("session_conversion_rate.by_session_dimension", {}, ErrorCode.E_TEMPLATE_PARAM),
        ("session_conversion_rate.by_session_dimension", {"dimension": "channel, device_type"},
         ErrorCode.E_TEMPLATE_PARAM),
        ("seller_defect_rate.total", {"snapshot_date": "2025-06-15"}, ErrorCode.E_TEMPLATE_PARAM),
    ],
)  # fmt: skip
def test_invalid_parameters_are_rejected(
    layer: SemanticLayer, template_id: str, params: dict[str, object], code: ErrorCode
) -> None:
    with pytest.raises(AgentError) as info:
        bind_params(layer.templates[template_id], params)
    assert info.value.code is code


def test_a_hostile_string_can_only_ever_become_one_literal(layer: SemanticLayer) -> None:
    """Defence in depth: even a value that bypassed the slug check stays a single literal."""
    t = layer.templates["gmv.by_top_category"]
    v = bind_params(t, {})
    v["top_category"] = "x'); DELETE FROM agg_daily_kpis; --"
    tree = sqlglot.parse(render(t, v), dialect="postgres")
    assert len(tree) == 1 and isinstance(tree[0], exp.Select)
    literals = [lit.this for lit in tree[0].find_all(exp.Literal) if lit.is_string]
    assert "x'); DELETE FROM agg_daily_kpis; --" in literals


def test_render_refuses_unbound_values(layer: SemanticLayer) -> None:
    with pytest.raises(AgentError):
        render(layer.templates["gmv.total"], {})


def test_parameter_registry_matches_the_approved_minimum() -> None:
    assert PARAMS["min_population"].minimum == 20
    assert PARAMS["limit"].maximum == 100
    assert set(PARAMS["dimension"].choices) == {
        "channel",
        "device_type",
        "landing_page_type",
        "visitor_type",
    }


# ------------------------------------------------------------------ unsupported combinations
@pytest.mark.parametrize(
    ("kpi", "breakdown", "filters", "reason_fragment"),
    [
        ("aov", "seller", (), "order-level KPI"),
        ("aov", "top_category", (), "order-level KPI"),
        ("order_count", "seller", (), "order-level KPI"),
        ("order_count", "total", ("top_category",), "order-level KPI"),
        ("cancellation_rate", "total", ("seller_id",), "order-level KPI"),
        ("session_conversion_rate", "top_category", (), "not attributable to sellers"),
        ("cart_abandonment_rate", "seller", (), "not attributable to sellers"),
        ("on_time_delivery_rate", "top_category", (), "several categories"),
        ("avg_delivery_days", "top_category", (), "several categories"),
        ("repeat_purchase_rate_90d", "seller", (), "acquisition cohort only"),
        ("customer_nmv_12m", "top_category", (), "acquisition cohort only"),
        ("cohort_retention_rate", "seller", (), "acquisition cohort only"),
        ("seller_defect_rate", "month", (), "trailing 90-day window"),
        ("gmv", "session_dimension", (), "checkout attribution"),
        ("nmv", "session_dimension_month", (), "checkout attribution"),
    ],
)
def test_unsupported_combinations_are_refused_with_the_catalog_reason(
    layer: SemanticLayer, kpi: str, breakdown: str, filters: tuple[str, ...], reason_fragment: str
) -> None:
    with pytest.raises(AgentError) as info:
        layer.select_template(kpi, breakdown, filters)
    assert info.value.code is ErrorCode.E_UNSUPPORTED
    assert reason_fragment in info.value.detail


def test_unknown_kpi_and_breakdown_are_refused(layer: SemanticLayer) -> None:
    for kpi, breakdown in (("profit", "total"), ("gmv", "weekday")):
        with pytest.raises(AgentError) as info:
            layer.select_template(kpi, breakdown)
        assert info.value.code is ErrorCode.E_UNSUPPORTED


def test_supported_combinations_resolve(layer: SemanticLayer) -> None:
    assert layer.select_template("gmv", "seller", ("top_category",)).id == "gmv.by_seller"
    assert layer.select_template("nmv", "top_category", ("seller_id",)).id == "nmv.by_top_category"
    assert (
        layer.select_template("session_conversion_rate", "session_dimension", ("dimension",)).id
        == "session_conversion_rate.by_session_dimension"
    )
    assert (
        layer.select_template("seller_defect_rate", "seller", ("seller_id",)).breakdown == "seller"
    )
