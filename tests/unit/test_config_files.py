"""Structural checks on YAML config so mistakes fail fast, before any phase consumes them."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
import yaml

CONFIG_DIR = Path(__file__).resolve().parents[2] / "config"


def load(name: str) -> dict[str, Any]:
    with (CONFIG_DIR / name).open(encoding="utf-8") as fh:
        data = yaml.safe_load(fh)
    assert isinstance(data, dict)
    return data


def test_kpi_catalog_has_at_least_ten_unique_well_formed_kpis() -> None:
    kpis = load("kpi_definitions.yaml")["kpis"]
    assert len(kpis) >= 10
    ids = [k["id"] for k in kpis]
    assert len(ids) == len(set(ids)), "duplicate KPI id"
    required = {"id", "name", "business_meaning", "formula", "unit", "direction", "sources"}
    for kpi in kpis:
        assert required <= kpi.keys(), kpi["id"]
        assert kpi["direction"] in {"higher_is_better", "lower_is_better"}
        assert kpi["unit"] in {"currency", "count", "ratio", "days"}
        assert all(src.startswith("mart.") for src in kpi["sources"])


def test_kpi_catalog_contains_no_values() -> None:
    for kpi in load("kpi_definitions.yaml")["kpis"]:
        assert not {"value", "target", "baseline"} & kpi.keys(), kpi["id"]


@pytest.mark.parametrize("profile", ["dev", "full"])
def test_generation_profiles(profile: str) -> None:
    cfg = load("data_generation.yaml")
    p = cfg["profiles"][profile]
    assert 0 < p["target_session_conversion_rate"] < 1
    assert p["customers"] > 0 and p["sellers"] > 0 and p["products"] > 0


def test_full_profile_meets_volume_requirement() -> None:
    assert load("data_generation.yaml")["profiles"]["full"]["target_orders"] >= 100_000


def test_categorical_distributions_sum_to_one() -> None:
    a = load("data_generation.yaml")["assumptions"]
    distributions = [
        a["customers"]["acquisition_channels"],
        a["sessions"]["device_mix"],
        a["orders"]["cancellation_reasons"],
        a["payments"]["methods"],
        a["sellers"]["tiers"],
        a["returns"]["reasons"],
    ]
    for dist in distributions:
        assert sum(dist.values()) == pytest.approx(1.0), dist


def test_seasonality_vectors() -> None:
    demand = load("data_generation.yaml")["assumptions"]["demand"]
    assert len(demand["weekly_seasonality"]) == 7
    assert len(demand["monthly_seasonality"]) == 12


def test_review_assumptions() -> None:
    reviews = load("data_generation.yaml")["assumptions"]["reviews"]
    assert set(reviews["rating_distribution"]) == {"1", "2", "3", "4", "5"}
    assert sum(reviews["rating_distribution"].values()) == pytest.approx(1.0)
    assert 0 < reviews["verified_review_rate"] < 1


# ------------------------------------------------------------------ cross-config consistency
# The generator, the KPI catalog and the seller risk rules must describe the same world.


def test_generator_respects_attribution_window() -> None:
    window = load("kpi_definitions.yaml")["conversion_attribution"]["attribution_window_minutes"]
    gen = load("data_generation.yaml")["assumptions"]["attribution"]
    assert gen["checkout_delay_minutes_max"] <= window
    for key in ("attributed_order_share", "multi_order_session_share", "anonymous_checkout_share"):
        assert 0 <= gen[key] <= 1, key


def test_generator_reasons_and_statuses_match_kpi_catalog() -> None:
    shared = load("kpi_definitions.yaml")["shared_definitions"]
    a = load("data_generation.yaml")["assumptions"]
    assert set(shared["seller_fault_cancellation_reasons"]) <= set(
        a["orders"]["cancellation_reasons"]
    )
    assert set(shared["seller_fault_return_reasons"]) <= set(a["returns"]["reasons"])
    assert set(a["returns"]["statuses"]) <= set(shared["return_statuses"])
    assert sum(a["returns"]["statuses"].values()) == pytest.approx(1.0)


def test_seller_risk_rules_are_consistent() -> None:
    risk = load("seller_risk_rules.yaml")
    shared = load("kpi_definitions.yaml")["shared_definitions"]
    assert risk["min_lines"] == shared["min_seller_lines_for_rate"]
    assert risk["tiers"] == ["insufficient_data", "high", "medium", "low"]
    for name, rule in risk["metrics"].items():
        if rule["direction"] == "higher_is_worse":
            assert rule["medium"] < rule["high"], name
        else:
            assert rule["direction"] == "lower_is_worse", name
            assert rule["medium"] > rule["high"], name
