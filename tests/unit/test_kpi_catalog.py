"""Tests for the KPI catalog schema and the semantics of key KPI definitions."""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import pytest
import yaml

from mgip.analytics.kpi_catalog import DEFAULT_CATALOG_PATH, KpiCatalog, load_kpi_catalog
from mgip.exceptions import ConfigError

EXPECTED_KPIS = {
    "gmv",
    "nmv",
    "net_revenue",
    "take_rate",
    "order_count",
    "aov",
    "session_conversion_rate",
    "cart_abandonment_rate",
    "repeat_purchase_rate_90d",
    "cohort_retention_rate",
    "customer_nmv_12m",
    "gross_margin_rate",
    "cancellation_rate",
    "return_rate",
    "on_time_delivery_rate",
    "avg_delivery_days",
    "seller_defect_rate",
}


@pytest.fixture(scope="module")
def catalog() -> KpiCatalog:
    return load_kpi_catalog()


@pytest.fixture
def raw() -> dict[str, Any]:
    with DEFAULT_CATALOG_PATH.open(encoding="utf-8") as fh:
        data: dict[str, Any] = yaml.safe_load(fh)
    return copy.deepcopy(data)


def write(tmp_path: Path, data: dict[str, Any]) -> Path:
    path = tmp_path / "kpis.yaml"
    path.write_text(yaml.safe_dump(data), encoding="utf-8")
    return path


# ------------------------------------------------------------------ catalog structure
def test_catalog_loads_with_expected_kpis(catalog: KpiCatalog) -> None:
    assert set(catalog.ids) == EXPECTED_KPIS


def test_every_kpi_documents_required_fields(catalog: KpiCatalog) -> None:
    for kpi in catalog.kpis:
        for field in (
            "business_meaning",
            "formula",
            "numerator",
            "grain",
            "period_date",
            "null_handling",
        ):
            assert getattr(kpi, field).strip(), f"{kpi.id}.{field}"
        assert kpi.edge_cases, kpi.id


def test_ratio_and_mean_kpis_have_denominators(catalog: KpiCatalog) -> None:
    for kpi in catalog.kpis:
        if kpi.aggregation in ("ratio", "mean"):
            assert kpi.denominator, kpi.id
            assert "NULL" in kpi.null_handling, f"{kpi.id} must state divide-by-zero behavior"
        else:
            assert kpi.denominator is None, kpi.id


@pytest.mark.parametrize(
    ("mutate", "message"),
    [
        (lambda k: k.update(denominator=None), "requires a denominator"),
        (lambda k: k.update(sources=["core.orders"]), "must be mart objects"),
        (lambda k: k.update(edge_cases=[]), "edge_cases"),
        (lambda k: k.update(unknown_field="x"), "unknown_field"),
        (lambda k: k.update(value=0.42), "value"),  # catalog must never store results
    ],
)
def test_invalid_definitions_rejected(
    tmp_path: Path, raw: dict[str, Any], mutate: Any, message: str
) -> None:
    target = next(k for k in raw["kpis"] if k["id"] == "cancellation_rate")
    mutate(target)
    with pytest.raises(ConfigError, match=message):
        load_kpi_catalog(write(tmp_path, raw))


def test_duplicate_ids_rejected(tmp_path: Path, raw: dict[str, Any]) -> None:
    raw["kpis"].append(copy.deepcopy(raw["kpis"][0]))
    with pytest.raises(ConfigError, match="duplicate KPI ids"):
        load_kpi_catalog(write(tmp_path, raw))


def test_missing_attribution_rule_rejected(tmp_path: Path, raw: dict[str, Any]) -> None:
    del raw["conversion_attribution"]["rules"]["denominator"]
    with pytest.raises(ConfigError, match="denominator"):
        load_kpi_catalog(write(tmp_path, raw))


def test_unreadable_catalog_raises_config_error(tmp_path: Path) -> None:
    with pytest.raises(ConfigError, match="Cannot read"):
        load_kpi_catalog(tmp_path / "missing.yaml")


# ------------------------------------------------------------------ key semantics
def test_gmv_is_gross_and_includes_cancelled(catalog: KpiCatalog) -> None:
    gmv = catalog.get("gmv")
    assert gmv.aggregation == "sum"
    assert "all statuses" in gmv.numerator
    assert "unit_price" in gmv.formula and "line_total" not in gmv.formula


def test_nmv_nets_cancellations_discounts_and_refunds(catalog: KpiCatalog) -> None:
    nmv = catalog.get("nmv")
    assert "non-cancelled" in nmv.formula and "refund_amount" in nmv.formula
    assert "line_total" in nmv.formula  # line_total is after discounts


def test_net_revenue_is_platform_commission_not_nmv(catalog: KpiCatalog) -> None:
    assert "commission_rate" in catalog.get("net_revenue").formula
    take = catalog.get("take_rate")
    assert (take.numerator, take.denominator) == ("net_revenue", "nmv")


def test_aov_denominator_is_non_cancelled_orders(catalog: KpiCatalog) -> None:
    aov = catalog.get("aov")
    assert aov.aggregation == "mean" and aov.grain == "order"
    assert aov.denominator is not None and "non-cancelled" in aov.denominator


def test_customer_metrics_guard_against_right_censoring(catalog: KpiCatalog) -> None:
    assert "at least 90 days" in (catalog.get("repeat_purchase_rate_90d").denominator or "")
    assert "at least 12 months" in (catalog.get("customer_nmv_12m").denominator or "")
    retention = catalog.get("cohort_retention_rate")
    assert "fixed cohort size" in (retention.denominator or "")
    assert "fully observed" in retention.null_handling


def test_delivery_sla_counts_overdue_undelivered_as_late(catalog: KpiCatalog) -> None:
    sla = catalog.get("on_time_delivery_rate")
    assert sla.grain == "shipment" and sla.period_date == "shipments.promised_delivery_date"
    assert "promised_delivery_date has passed" in (sla.denominator or "")
    assert "counts as late" in sla.null_handling


def test_seller_defect_rate_uses_shared_fault_definitions(catalog: KpiCatalog) -> None:
    defect = catalog.get("seller_defect_rate")
    for ref in (
        "seller_fault_cancellation_reasons",
        "seller_handling_sla_days",
        "seller_fault_return_reasons",
        "negative_review_max_rating",
    ):
        assert ref in defect.numerator, ref
    assert "min_seller_lines_for_rate" in defect.null_handling
    assert "fct_reviews" in " ".join(defect.sources)


def test_conversion_kpis_reference_attribution_rules(catalog: KpiCatalog) -> None:
    conv = catalog.get("session_conversion_rate")
    assert conv.period_date == "sessions.session_start_ts"
    assert "conversion_attribution" in conv.numerator
    assert "bots excluded" in (conv.denominator or "")
    assert catalog.get("cart_abandonment_rate").period_date == conv.period_date


def test_return_rate_applies_maturity_window(catalog: KpiCatalog) -> None:
    assert "return_window_days" in (catalog.get("return_rate").denominator or "")
