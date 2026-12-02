"""Phase 7C: the business semantic catalog against the approved KPI catalog (no database)."""

from __future__ import annotations

import shutil
from pathlib import Path

import pytest
import yaml

from mgip.agent.semantic.catalog import (
    DEFAULT_CATALOG_PATH,
    DOC_PATH,
    REQUIRED_CONCEPTS,
    SemanticLayer,
    load_semantic_layer,
    render_markdown,
)
from mgip.agent.semantic.templates import DEFAULT_TEMPLATES_DIR
from mgip.analytics.kpi_catalog import load_kpi_catalog
from mgip.exceptions import ConfigError

# The 17 KPIs named in the Phase 7C brief, as a user would write them
BRIEF_NAMES = {
    "GMV": "gmv",
    "NMV": "nmv",
    "Platform net revenue": "net_revenue",
    "Take rate": "take_rate",
    "Orders": "order_count",
    "AOV": "aov",
    "Session conversion": "session_conversion_rate",
    "Cart abandonment": "cart_abandonment_rate",
    "90-day repeat purchase": "repeat_purchase_rate_90d",
    "Cohort retention": "cohort_retention_rate",
    "12-month customer NMV": "customer_nmv_12m",
    "Seller gross margin": "gross_margin_rate",
    "Cancellation rate": "cancellation_rate",
    "Item return rate": "return_rate",
    "On-time delivery SLA": "on_time_delivery_rate",
    "Average delivery days": "avg_delivery_days",
    "Seller defect rate": "seller_defect_rate",
}
CARD_FIELDS = {
    "name", "aliases", "business_meaning", "formula", "numerator", "denominator", "unit", "format",
    "source_views", "breakdowns", "filters", "time_basis", "null_vs_zero", "null_handling",
    "minimum_population", "limitations", "edge_cases", "example_questions", "caveats",
}  # fmt: skip


@pytest.fixture(scope="module")
def layer() -> SemanticLayer:
    return load_semantic_layer()


def test_catalog_covers_exactly_the_17_approved_kpis(layer: SemanticLayer) -> None:
    kpis = load_kpi_catalog()
    assert len(kpis.ids) == 17
    assert set(layer.catalog.kpis) == set(kpis.ids)
    assert layer.catalog.kpi_catalog_version == kpis.version
    assert {name: layer.find_kpi(name) for name in BRIEF_NAMES} == BRIEF_NAMES


def test_every_kpi_card_is_complete_and_definitions_are_not_redefined(layer: SemanticLayer) -> None:
    kpis = load_kpi_catalog()
    for kpi_id in kpis.ids:
        card = layer.kpi_card(kpi_id)
        assert set(card) >= CARD_FIELDS, kpi_id
        d = kpis.get(kpi_id)
        # definitional fields come verbatim from config/kpi_definitions.yaml
        for f in ("name", "business_meaning", "formula", "numerator", "denominator", "unit"):
            assert card[f] == getattr(d, f), (kpi_id, f)
        assert card["edge_cases"] == list(d.edge_cases)
        assert card["source_views"] and card["breakdowns"] and len(card["example_questions"]) >= 2
        assert "total" in card["breakdowns"]
        assert {c["id"] for c in card["caveats"]} >= {"synthetic_data", "blank_vs_zero"}


def test_business_catalog_file_carries_no_definitional_fields() -> None:
    raw = yaml.safe_load(DEFAULT_CATALOG_PATH.read_text(encoding="utf-8"))
    for kpi_id, card in raw["kpis"].items():
        assert not {"formula", "numerator", "denominator", "business_meaning", "unit"} & set(
            card
        ), kpi_id


def test_required_concepts_and_their_caveats(layer: SemanticLayer) -> None:
    ids = {c.id for c in layer.catalog.concepts}
    assert ids >= REQUIRED_CONCEPTS
    by_id = {c.id: c for c in layer.catalog.concepts}
    assert by_id["synthetic_data"].applies_to == "all"
    assert by_id["blank_vs_zero"].applies_to == "all"
    assert "seller_defect_rate" in by_id["seller_min_20_lines"].applies_to
    assert set(by_id["session_attribution_limits"].applies_to) == {
        "session_conversion_rate",
        "cart_abandonment_rate",
    }
    assert "synthetic" in layer.catalog.synthetic_data_disclaimer.lower()
    assert "not" in layer.catalog.synthetic_data_disclaimer.lower()


def test_aliases_are_unique_and_lookup_is_exact(layer: SemanticLayer) -> None:
    seen: dict[str, str] = {}
    for kpi_id, ctx in layer.catalog.kpis.items():
        for a in ctx.aliases:
            assert seen.setdefault(a, kpi_id) == kpi_id, a
    assert layer.find_kpi("  Average   ORDER value ") == "aov"
    assert layer.find_kpi("average order") is None  # no fuzzy matching
    assert layer.find_kpi("revenue") is None  # ambiguous words resolve to nothing


def test_generated_doc_is_in_sync(layer: SemanticLayer) -> None:
    assert DOC_PATH.read_text(encoding="utf-8") == render_markdown(layer), (
        "docs/AGENT_SEMANTIC_LAYER.md is stale: regenerate it with render_markdown"
    )


# ------------------------------------------------------------------ fails closed
def _copy(tmp_path: Path) -> tuple[Path, Path]:
    cat = tmp_path / "catalog.yaml"
    shutil.copy(DEFAULT_CATALOG_PATH, cat)
    tdir = tmp_path / "templates"
    shutil.copytree(DEFAULT_TEMPLATES_DIR, tdir)
    return cat, tdir


def _edit_catalog(path: Path, fn) -> None:  # type: ignore[no-untyped-def]
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    fn(raw)
    path.write_text(yaml.safe_dump(raw, sort_keys=False), encoding="utf-8")


@pytest.mark.parametrize(
    ("mutate", "message"),
    [
        (lambda r: r["kpis"]["aov"].update(formula="SUM(x)"), "must not redefine"),
        (lambda r: r["kpis"]["gmv"].update(numerator="x"), "must not redefine"),
        (lambda r: r["kpis"].pop("nmv"), "missing ['nmv']"),
        (lambda r: r["kpis"]["nmv"]["aliases"].append("gmv"), "alias 'gmv'"),
        (lambda r: r["kpis"]["aov"]["format"].update(style="percent"), "does not fit unit"),
        (lambda r: r["kpis"]["aov"].update(time_basis="session_date"), "time basis"),
        (lambda r: r["kpis"]["aov"].update(time_basis="nope"), "unknown time basis"),
        (lambda r: r.update(kpi_catalog_version=99), "kpi_catalog_version"),
        (lambda r: r["concepts"].pop(), "required concepts missing"),
        (lambda r: r["kpis"]["gmv"]["concepts"].remove("multi_seller_grain"), "applying"),
    ],
)
def test_inconsistent_catalogs_are_rejected(tmp_path: Path, mutate, message: str) -> None:  # type: ignore[no-untyped-def]
    cat, tdir = _copy(tmp_path)
    _edit_catalog(cat, mutate)
    with pytest.raises(ConfigError, match=None) as info:
        load_semantic_layer(cat, tdir)
    assert message in str(info.value)


def _add_template(tdir: Path, kpi: str, item: dict[str, object]) -> None:
    path = tdir / f"{kpi}.yaml"
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    raw["templates"].append(item)
    path.write_text(yaml.safe_dump(raw, sort_keys=False), encoding="utf-8")


BAD_TEMPLATES = [
    # an order-level KPI split by seller: refused by the catalog's unsupported list
    ("aov", {"id": "aov.by_seller", "breakdown": "seller", "title": "x", "sources": ["fct_orders"],
             "params": [], "key_columns": [], "sql": "SELECT COUNT(*) AS value FROM fct_orders"},
     "unsupported"),
    # a source that is not on the agent allowlist
    ("gmv", {"id": "gmv.by_session", "breakdown": "session_dimension", "title": "x",
             "sources": ["fct_sessions"], "params": [], "key_columns": [],
             "sql": "SELECT COUNT(*) AS value FROM fct_sessions"}, "allowlist"),
    # a schema-qualified table (core / ops are never allowed)
    ("gmv", {"id": "gmv.raw", "breakdown": "carrier", "title": "x", "sources": ["orders"],
             "params": [], "key_columns": [], "sql": "SELECT COUNT(*) AS value FROM core.orders"},
     "schema-qualified"),
    # placeholders differ from declared params
    ("gmv", {"id": "gmv.carrier", "breakdown": "carrier", "title": "x", "sources": ["agg_daily_kpis"],
             "params": [], "key_columns": [],
             "sql": "SELECT SUM(gmv) AS value FROM agg_daily_kpis WHERE date_key >= :period_start"},
     "placeholders"),
    # an undeclared parameter name
    ("gmv", {"id": "gmv.carrier", "breakdown": "carrier", "title": "x", "sources": ["agg_daily_kpis"],
             "params": ["anything"], "key_columns": [],
             "sql": "SELECT SUM(gmv) AS value FROM agg_daily_kpis WHERE gmv > :anything"},
     "unknown parameters"),
    # more than one statement / not a SELECT
    ("gmv", {"id": "gmv.carrier", "breakdown": "carrier", "title": "x", "sources": ["agg_daily_kpis"],
             "params": [], "key_columns": [],
             "sql": "SELECT 1 AS value FROM agg_daily_kpis; DELETE FROM agg_daily_kpis"},
     "exactly one SELECT"),
    # a second template for the same (kpi, breakdown)
    ("gmv", {"id": "gmv.total2", "breakdown": "total", "title": "x", "sources": ["agg_daily_kpis"],
             "params": [], "key_columns": [], "sql": "SELECT SUM(gmv) AS value FROM agg_daily_kpis"},
     "duplicate breakdown"),
]  # fmt: skip


@pytest.mark.parametrize(("kpi", "item", "message"), BAD_TEMPLATES)
def test_unsafe_or_inconsistent_templates_are_rejected(
    tmp_path: Path, kpi: str, item: dict[str, object], message: str
) -> None:
    cat, tdir = _copy(tmp_path)
    _add_template(tdir, kpi, item)
    with pytest.raises(ConfigError) as info:
        load_semantic_layer(cat, tdir)
    assert message in str(info.value)
