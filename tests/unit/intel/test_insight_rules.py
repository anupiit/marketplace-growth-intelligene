"""Phase 9B rules I01-I07: positive, negative, boundary and missing-data cases (hand-computed).

I01 tests in this file pin rules VERSION 1 (config/insight_rules_v1.yaml) to prove it is still
reproducible; version 2 (P1 / P2) is tested in test_insight_rules_v2.py.
"""

from __future__ import annotations

from datetime import date
from typing import Any

import pytest

from mgip.agent.intel.config import V1_RULES_PATH, default_insight_config, load_insight_config
from mgip.agent.intel.model import RuleOutcome
from tests.unit.intel.fixtures import (
    Y24,
    Y25,
    D,
    amount,
    detect,
    engine,
    fresh,
    month,
    monthly,
    rate,
    segments,
    sellers,
)


def fired(o: RuleOutcome) -> Any:
    assert o.status == "fired", (o.status, o.reason)
    assert o.insight is not None and o.insight.verification.ok, o.insight
    return o.insight


# ---------------------------------------------------------------------------- I01 (version 1)
V1 = engine(load_insight_config(V1_RULES_PATH))


def i01(gmv: tuple[Any, Any], nmv: tuple[Any, Any], **extra: Any) -> dict[str, Any]:
    return {**amount("gmv.total", *gmv, "gmv"), **amount("nmv.total", *nmv, "nmv"), **extra}


def test_i01_gmv_up_nmv_down_fires_with_both_values_as_evidence() -> None:
    b = fresh()
    ins = fired(detect("I01", i01((1100, 1000), (900, 1000)), bundle=b, eng=V1))
    values = {b.items[i].value for i in ins.value_evidence}
    assert values == {D(1100), D(1000), D(900)}
    gap = next(e for e in b.items.values() if e.operation == "relative_change_gap")
    assert gap.value == D("0.2") and gap.unit == "percentage_points"  # +10 % minus -10 %
    assert {s.kind for s in ins.statements} == {"observed", "hypothesis", "recommendation"}


def test_i01_both_rising_together_does_not_fire() -> None:
    o = detect("I01", i01((1100, 1000), (1100, 1000)), eng=V1)
    assert o.status == "not_fired" and dict(o.measures)["gap_pp"] == "0.0000"


@pytest.mark.parametrize(
    ("gmv", "nmv", "status"),
    [
        ((1050, 1000), (950, 1000), "fired"),  # exactly 5 % both ways: thresholds are inclusive
        (("1049.99", 1000), (950, 1000), "not_fired"),  # GMV just below 5 %
        ((1120, 1000), (1060, 1000), "fired"),  # same direction, gap 6 pp >= 5 pp
        (("1109.99", 1000), (1060, 1000), "not_fired"),  # gap just below 5 pp
    ],
)
def test_i01_thresholds_are_inclusive_at_the_boundary(gmv: Any, nmv: Any, status: str) -> None:
    assert detect("I01", i01(gmv, nmv), eng=V1).status == status


@pytest.mark.parametrize("prev", [0, -10])
def test_i01_zero_or_negative_baseline_is_not_assessed(prev: int) -> None:
    o = detect("I01", i01((1100, 1000), (900, prev)), eng=V1)
    assert o.status == "not_assessed" and "zero or negative" in o.reason


def test_i01_missing_period_and_missing_input_are_not_assessed() -> None:
    from tests.unit.agent.analysis_fixtures import result  # noqa: PLC0415

    inputs = i01((1100, 1000), (900, 1000))
    inputs["nmv.previous"] = result("nmv.total", [], Y24)
    assert detect("I01", inputs).status == "not_assessed"
    del inputs["nmv.previous"]
    o = detect("I01", inputs)
    assert o.status == "not_assessed" and "missing" in o.reason


def test_i01_context_kpis_and_provisional_flag() -> None:
    extra = {
        **rate("cancellation_rate.total", (60, 1000), (50, 1000), "cancel"),
        "nmv_months.main": monthly(
            "nmv.monthly", [(month(2025, 12), 90, 1)], is_refund_mature=False
        ),
    }
    ins = fired(detect("I01", i01((1100, 1000), (900, 1000), **extra), eng=V1))
    assert ins.provisional is True
    assert len(ins.by_kind("observed")) == 4  # GMV, NMV, the gap, the cancellation rate


# ---------------------------------------------------------------------------- I02
def i02(conv: Any, ab: Any, hist: list[Any] | None = None) -> dict[str, Any]:
    out = {
        **rate("session_conversion_rate.total", *conv, "conv"),
        **rate("cart_abandonment_rate.total", *ab, "abandon"),
    }
    if hist is not None:
        out["abandon_hist.main"] = monthly(
            "cart_abandonment_rate.monthly",
            [(date(2024, m, 1), v, 1000) for m, v in enumerate(hist, start=1)],
        )
    return out


GOOD_CONV = ((450, 10000), (300, 10000))  # 3.0 % -> 4.5 %


def test_i02_conversion_up_and_abandonment_worse_fires() -> None:
    ins = fired(detect("I02", i02(GOOD_CONV, ((710, 1000), (700, 1000)))))
    assert ins.kpis == ("session_conversion_rate", "cart_abandonment_rate")


def test_i02_abandonment_improved_but_still_at_or_above_its_median_fires() -> None:
    ins = fired(detect("I02", i02(GOOD_CONV, ((700, 1000), (710, 1000)), [650] * 12)))
    assert any("median" in s.text for s in ins.by_kind("observed"))


def test_i02_abandonment_improved_and_below_its_median_does_not_fire() -> None:
    assert detect("I02", i02(GOOD_CONV, ((700, 1000), (710, 1000)), [750] * 12)).status == (
        "not_fired"
    )


def test_i02_without_full_history_an_improved_abandonment_is_not_assessed() -> None:
    o = detect("I02", i02(GOOD_CONV, ((700, 1000), (710, 1000)), [650] * 11))
    assert o.status == "not_assessed" and "history" in o.reason


@pytest.mark.parametrize(
    ("conv", "status"),
    [
        (((400, 10000), (300, 10000)), "fired"),  # +1.0 pp exactly
        (((399, 10000), (300, 10000)), "not_fired"),  # +0.99 pp
        (((300, 10000), (400, 10000)), "not_fired"),  # conversion fell
    ],
)
def test_i02_conversion_materiality_boundary(conv: Any, status: str) -> None:
    assert detect("I02", i02(conv, ((710, 1000), (700, 1000)))).status == status


def test_i02_small_population_and_zero_baseline_are_not_assessed() -> None:
    small = i02(((45, 499), (30, 499)), ((710, 1000), (700, 1000)))
    assert detect("I02", small).status == "not_assessed"
    zero = i02(((450, 10000), (0, 10000)), ((710, 1000), (700, 1000)))
    assert detect("I02", zero).status == "not_assessed"


# ---------------------------------------------------------------------------- I03
TOP_CUR = [105, 95, 85, 75, 65, 55, 45, 35, 25, 15, 10, 5]  # top 10 = 600 of 1000
TOP_PREV = [80, 70, 60, 55, 50, 45, 35, 25, 20, 10, 8, 5]  # top 10 = 450 of 1000


def i03(cur: list[int], prev: list[int], scope: int = 25) -> dict[str, Any]:
    totals = amount("gmv.total", 1000, 1000, "gmv")
    return {
        "sellers.main": sellers(cur, scope, Y25),
        "sellers.previous": sellers(prev, scope, Y24),
        "sellers.total_current": totals["gmv.main"],
        "sellers.total_previous": totals["gmv.previous"],
    }


def test_i03_high_top_ten_share_fires_with_cumulative_share_evidence() -> None:
    b = fresh()
    inputs = i03(TOP_CUR, TOP_PREV)
    ins = fired(detect("I03", inputs, bundle=b))
    cur = b.items[ins.value_evidence[0]]
    assert cur.operation == "cumulative_share:value" and cur.value == D("0.6")
    assert dict(detect("I03", inputs).measures)["top_share_change_pp"] == "15.0000"
    assert len(ins.by_kind("measured")) == 3  # the three largest sellers' shares


def test_i03_low_and_stable_concentration_does_not_fire() -> None:
    flat = [40, 40, 40, 40, 40, 40, 40, 40, 40, 40, 30, 20]  # top 10 = 400 (40 %)
    flat_prev = [39, 39, 39, 39, 39, 39, 39, 39, 39, 39, 30, 20]  # 39 %: +1 pp
    assert detect("I03", i03(flat, flat_prev)).status == "not_fired"


def test_i03_rising_concentration_alone_fires_at_the_boundary() -> None:
    cur = [45] * 10 + [10, 5]  # 45 %
    prev = [42] * 10 + [10, 5]  # 42 %: +3 pp exactly
    assert detect("I03", i03(cur, prev)).status == "fired"


def test_i03_too_few_sellers_in_scope_is_not_assessed() -> None:
    o = detect("I03", i03(TOP_CUR, TOP_PREV, scope=15))
    assert o.status == "not_assessed" and "sellers in scope" in o.reason


# ---------------------------------------------------------------------------- I04 / I05
def carriers(cur: dict[str, Any], prev: dict[str, Any], template: str = "on_time_delivery_rate"):
    key = "carrier" if template == "on_time_delivery_rate" else "top_category"
    t = f"{template}.by_{key}"
    alias = "carrier" if key == "carrier" else "category"
    return {
        f"{alias}.main": segments(t, key, cur, Y25),
        f"{alias}.previous": segments(t, key, prev, Y24),
    }


def test_i04_carrier_deterioration_fires_with_rate_and_mix_components() -> None:
    inputs = carriers(
        {"carrier_a": (870, 1000), "carrier_b": (900, 1000)},
        {"carrier_a": (900, 1000), "carrier_b": (900, 1000)},
    )
    ins = fired(detect("I04", inputs))
    assert ins.segments == ("carrier_a",)
    measured = ins.by_kind("measured")
    assert len(measured) == 1 and "rate component" in measured[0].text
    assert "measured_not_causal" in ins.caveat_ids


@pytest.mark.parametrize(
    ("cur_a", "status"),
    [((880, 1000), "fired"), ((881, 1000), "not_fired"), ((930, 1000), "not_fired")],
)
def test_i04_segment_threshold_is_two_points_and_only_deterioration(
    cur_a: Any, status: str
) -> None:
    inputs = carriers({"carrier_a": cur_a, "carrier_b": (900, 1000)},
                      {"carrier_a": (900, 1000), "carrier_b": (900, 1000)})  # fmt: skip
    assert detect("I04", inputs).status == status


def test_i04_tiny_or_one_period_segments_are_skipped_not_reported() -> None:
    inputs = carriers(
        {"carrier_a": (100, 150), "carrier_b": (900, 1000), "carrier_new": (10, 1000)},
        {"carrier_a": (140, 150), "carrier_b": (900, 1000)},
    )
    o = detect("I04", inputs)
    assert o.status == "not_fired"  # carrier_a (150 shipments) and carrier_new are never judged
    assert dict(o.measures)["segments_assessed"] == "1"
    only_small = carriers({"carrier_a": (100, 150)}, {"carrier_a": (140, 150)})
    assert detect("I04", only_small).status == "not_assessed"


def test_i04_unmeasurable_segment_keeps_the_finding_without_a_decomposition() -> None:
    inputs = carriers(
        {"carrier_a": (870, 1000), "carrier_z": (None, None)},
        {"carrier_a": (900, 1000), "carrier_z": (None, None)},
    )
    ins = fired(detect("I04", inputs))
    assert ins.by_kind("measured") == ()
    assert any("decomposition was not possible" in x for x in ins.limitations)


def test_i05_category_return_increase_fires_and_suggests_a_category_drill_down() -> None:
    inputs = carriers(
        {"fashion": (130, 1000), "electronics": (50, 1000)},
        {"fashion": (100, 1000), "electronics": (50, 1000)},
        template="return_rate",
    )
    ins = fired(detect("I05", inputs))
    assert ins.segments == ("fashion",)
    assert ins.investigations[0].proposal.top_category == "fashion"


def test_i05_falling_return_rate_is_not_a_finding() -> None:
    inputs = carriers({"fashion": (70, 1000)}, {"fashion": (100, 1000)}, template="return_rate")
    assert detect("I05", inputs).status == "not_fired"


# ---------------------------------------------------------------------------- I06
def reasons(cur: dict[str, int], prev: dict[str, int], orders: int = 10000) -> dict[str, Any]:
    t = "cancellation_rate.by_cancellation_reason"
    return {
        "reason.main": segments(t, "cancellation_reason",
                                {k: (v, orders) for k, v in cur.items()}, Y25),
        "reason.previous": segments(t, "cancellation_reason",
                                    {k: (v, orders) for k, v in prev.items()}, Y24),
    }  # fmt: skip


def test_i06_one_reason_dominating_the_change_fires() -> None:
    ins = fired(detect("I06", reasons({"x": 300, "y": 200}, {"x": 150, "y": 200})))
    assert ins.segments == ("x",)


def test_i06_spread_change_or_small_change_does_not_fire() -> None:
    spread = reasons({"x": 150, "y": 150, "z": 150}, {"x": 100, "y": 100, "z": 100})
    assert detect("I06", spread).status == "not_fired"  # each reason a third of the change
    small = reasons({"x": 350, "y": 200}, {"x": 300, "y": 200})  # +0.5 pp
    assert detect("I06", small).status == "not_fired"


def test_i06_half_of_the_change_is_enough_and_small_populations_are_not_assessed() -> None:
    half = reasons({"x": 150, "y": 150}, {"x": 75, "y": 75})  # +1.5 pp, 50 % each
    assert detect("I06", half).status == "fired"
    assert detect("I06", reasons({"x": 30}, {"x": 15}, orders=400)).status == "not_assessed"


# ---------------------------------------------------------------------------- I07
def take(cur: dict[str, Any], prev: dict[str, Any]) -> dict[str, Any]:
    t = "take_rate.by_top_category"
    return {
        "category.main": segments(t, "top_category", cur, Y25),
        "category.previous": segments(t, "top_category", prev, Y24),
    }


def test_i07_mix_shift_with_unchanged_category_rates_fires() -> None:
    b = fresh()
    # rates 10 % and 20 % in both years; weights move from 80/20 to 20/80: 12 % -> 18 %
    fired(detect("I07", take({"a": (20, 200), "b": (160, 800)},
                                   {"a": (80, 800), "b": (40, 200)}), bundle=b))  # fmt: skip
    sums = {e.operation: e.value for e in b.items.values() if e.operation.endswith("_sum")}
    assert sums["rate_component_sum"] == 0 and sums["mix_component_sum"] == D("0.06")


def test_i07_rate_driven_change_does_not_fire() -> None:
    o = detect("I07", take({"a": (60, 500), "b": (110, 500)}, {"a": (50, 500), "b": (100, 500)}))
    assert o.status == "not_fired" and "rate component is larger" in o.reason


def test_rules_configuration_is_versioned_and_complete() -> None:
    cfg, v1 = default_insight_config(), load_insight_config(V1_RULES_PATH)
    assert (cfg.version, v1.version) == (2, 1)
    assert set(cfg.priority) == {f"I0{i}" for i in range(1, 8)}
    # P2 keeps the 200-observation segment minimum; all shared thresholds are unchanged
    assert cfg.materiality == v1.materiality and cfg.materiality.segment_rate.min_population == 200
    assert (cfg.rules.I02, cfg.rules.I03, cfg.rules.I06) == (
        v1.rules.I02,
        v1.rules.I03,
        v1.rules.I06,
    )


def test_i01_an_unmeasurable_context_kpi_is_omitted_and_explained() -> None:
    extra = rate("return_rate.total", (0, 0), (72, 1000), "returns")  # current: no mature lines
    ins = fired(detect("I01", i01((1100, 1000), (900, 1000), **extra), eng=V1))
    assert len(ins.by_kind("observed")) == 3  # GMV, NMV, gap; the return rate is not shown
    assert any("not measurable in both periods yet" in x for x in ins.limitations)
    assert all("not measurable" not in s.text for s in ins.statements)


def test_change_sentences_name_each_period_next_to_its_value() -> None:
    b = fresh()
    ins = fired(detect("I01", i01((1100, 1000), (900, 1000)), bundle=b, eng=V1))
    from mgip.agent.verify import render  # noqa: PLC0415

    text = render(ins.by_kind("observed")[0].text, b)
    assert "(2024-01-01 to 2024-12-31) to $1,100.00 (2025-01-01 to 2025-12-31)" in text
