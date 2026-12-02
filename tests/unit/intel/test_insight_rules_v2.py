"""Rules version 2: approved corrections P1 (I01 on the NMV-to-GMV ratio) and P2 (I04 / I05 judge
quarterly or longer periods only). Version 1 stays reproducible (test_insight_rules.py)."""

from __future__ import annotations

from datetime import date
from decimal import Decimal, localcontext
from typing import Any

import pytest

from mgip.agent.analysis.evidence import PRECISION
from mgip.agent.graph.intent import Plan, resolve
from mgip.agent.intel.config import V1_RULES_PATH, load_insight_config
from mgip.agent.intel.model import PeriodPair
from mgip.agent.intel.rules import explain
from mgip.agent.verify import render
from tests.unit.agent.analysis_fixtures import layer, result
from tests.unit.intel import test_insight_rules as rules_t
from tests.unit.intel.fixtures import Y24, detect, engine, fresh, monthly

V1 = engine(load_insight_config(V1_RULES_PATH))
V2 = engine()


def fired(o: Any) -> Any:
    assert o.status == "fired", (o.status, o.reason)
    assert o.insight is not None and o.insight.verification.ok
    return o.insight


# ---------------------------------------------------------------------------- P1 (I01)
def test_p1_nmv_falling_against_gmv_fires_on_the_ratio_with_traceable_evidence() -> None:
    b = fresh()
    ins = fired(detect("I01", rules_t.i01((1100, 1000), (900, 1000)), bundle=b, eng=V2))
    assert ins.title == "Net merchandise value changed relative to gross merchandise value"
    ratios = [b.items[i] for i in ins.value_evidence if b.items[i].operation == "nmv_to_gmv_ratio"]
    with localcontext(PRECISION):  # the engine's 50-digit arithmetic
        assert [r.value for r in ratios] == [Decimal(900) / Decimal(1100), Decimal(1)]
        for r in ratios:  # each ratio is NMV / GMV of the same period, both inputs recorded
            nmv, gmv = (b.items[i] for i in r.inputs)
            assert (nmv.metric_id, gmv.metric_id) == ("nmv", "gmv")
            assert r.value == nmv.value / gmv.value  # type: ignore[operator]
    first = render(ins.by_kind("observed")[0].text, b)
    assert first.startswith("NMV as a share of GMV decreased from 100.00%")
    assert ("I01.criterion", "nmv_gmv_ratio") in ins.thresholds


def test_p1_strong_simultaneous_growth_no_longer_fires() -> None:
    # January 2024 in the v1 calibration: GMV +533.6 %, NMV +547.5 %, ratio +2.2 %
    inputs = rules_t.i01(("6336.121", 1000), ("6475.211", 1000))
    assert fired(detect("I01", inputs, eng=V1))  # v1: pp gap -13.9 >= 5 -> fired
    o = detect("I01", inputs, eng=V2)
    assert o.status == "not_fired" and dict(o.measures)["ratio_change_pct"] == "2.1952"


def test_p1_growth_in_the_same_direction_is_never_called_opposite() -> None:
    b = fresh()
    ins = fired(detect("I01", rules_t.i01((1100, 1000), (960, 800)), bundle=b, eng=V2))
    texts = [render(s.text, b) for s in ins.statements]
    assert texts[1].startswith("Gross Merchandise Value (GMV) increased")
    assert texts[2].startswith("Net Merchandise Value (NMV) increased")
    assert not any("opposite" in t or "moved differently" in t for t in (*texts, ins.title))


@pytest.mark.parametrize(
    ("nmv_now", "status"), [(840, "fired"), ("839.99", "not_fired"), (760, "fired")]
)
def test_p1_threshold_is_an_inclusive_five_percent_either_way(nmv_now: Any, status: str) -> None:
    # ratio 80 % -> 84 % is +5.0 % exactly; 76 % is -5.0 %
    assert detect("I01", rules_t.i01((1000, 1000), (nmv_now, 800)), eng=V2).status == status


@pytest.mark.parametrize(
    ("gmv", "nmv", "why"),
    [
        ((0, 1000), (900, 1000), "GMV is zero"),  # current GMV zero
        ((1000, 0), (900, 0), "GMV is zero"),  # comparison GMV zero
        ((1000, -5), (900, 1), "GMV is zero or negative"),
        ((1000, 1000), (900, 0), "zero or negative in the comparison period"),  # NMV baseline 0
        ((1000, 1000), (900, -10), "zero or negative in the comparison period"),
    ],
)
def test_p1_undefined_ratios_never_produce_a_finding(gmv: Any, nmv: Any, why: str) -> None:
    o = detect("I01", rules_t.i01(gmv, nmv), eng=V2)
    assert o.status == "not_assessed" and o.insight is None and why in o.reason


def test_p1_missing_gmv_period_is_not_assessed() -> None:
    inputs = rules_t.i01((1100, 1000), (900, 1000))
    inputs["gmv.previous"] = result("gmv.total", [], Y24)
    assert detect("I01", inputs, eng=V2).status == "not_assessed"


def test_p1_keeps_the_provisional_flag_and_context_kpis() -> None:
    extra = {
        **rules_t.rate("cancellation_rate.total", (60, 1000), (50, 1000), "cancel"),
        "nmv_months.main": monthly(
            "nmv.monthly", [(date(2025, 12, 1), 90, 1)], is_refund_mature=False
        ),
    }
    ins = fired(detect("I01", rules_t.i01((1100, 1000), (900, 1000), **extra), eng=V2))
    assert ins.provisional is True and len(ins.by_kind("observed")) == 4


# ---------------------------------------------------------------------------- P2 (I04 / I05)
MONTH = PeriodPair.year_on_year(date(2025, 3, 1), date(2025, 3, 31))
QUARTER = PeriodPair.year_on_year(date(2025, 7, 1), date(2025, 9, 30))
DAYS_89 = PeriodPair(date(2025, 2, 1), date(2025, 4, 30), date(2024, 2, 1), date(2024, 4, 30))
DAYS_88 = PeriodPair(date(2025, 2, 1), date(2025, 4, 29), date(2024, 2, 1), date(2024, 4, 29))
I04_IN = {"carrier_a": (870, 1000), "carrier_b": (900, 1000)}, {
    "carrier_a": (900, 1000), "carrier_b": (900, 1000)}  # fmt: skip


def at(e: Any, rule: str, pair: PeriodPair, inputs: dict[str, Any]) -> Any:
    return e.detect(rule, pair, inputs, fresh())


@pytest.mark.parametrize(
    ("pair", "status"),
    [(MONTH, "not_applicable"), (DAYS_88, "not_applicable"), (DAYS_89, "fired"),
     (QUARTER, "fired"), (PeriodPair.year_on_year(date(2025, 1, 1), date(2025, 12, 31)), "fired")],
)  # fmt: skip
def test_p2_i04_judges_quarterly_or_longer_periods_only(pair: PeriodPair, status: str) -> None:
    o = at(V2, "I04", pair, rules_t.carriers(*I04_IN))
    assert o.status == status
    if status == "not_applicable":
        assert o.insight is None and "quarterly or longer" in o.reason


def test_p2_i05_monthly_is_out_of_scope_and_quarterly_still_fires() -> None:
    inputs = rules_t.carriers({"fashion": (130, 1000)}, {"fashion": (100, 1000)},
                              template="return_rate")  # fmt: skip
    assert at(V2, "I05", MONTH, inputs).status == "not_applicable"
    assert at(V2, "I05", QUARTER, inputs).status == "fired"


def test_p2_keeps_the_200_minimum_and_insufficient_data_handling() -> None:
    small = rules_t.carriers({"carrier_a": (100, 199)}, {"carrier_a": (140, 199)})
    assert at(V2, "I04", QUARTER, small).status == "not_assessed"
    edge = rules_t.carriers({"carrier_a": (174, 200)}, {"carrier_a": (180, 200)})  # -3 pp, n=200
    assert at(V2, "I04", QUARTER, edge).status == "fired"


def test_p2_version_1_still_judges_months() -> None:
    assert at(V1, "I04", MONTH, rules_t.carriers(*I04_IN)).status == "fired"


def test_p2_answer_attached_monthly_question_gets_no_insight() -> None:
    plan = resolve(explain("on_time_delivery_rate", "carrier", MONTH), layer())
    assert isinstance(plan, Plan)
    inputs = rules_t.carriers(*I04_IN)
    report = V2.from_answer(plan, {"main": inputs["carrier.main"],
                                   "previous": inputs["carrier.previous"]})  # fmt: skip
    assert report is not None and [o.status for o in report.outcomes] == ["not_applicable"]
    assert report.insights == []


# ---------------------------------------------------------------------------- unaffected rules
UNAFFECTED = {
    "I02": [rules_t.i02(rules_t.GOOD_CONV, ((710, 1000), (700, 1000))),
            rules_t.i02(rules_t.GOOD_CONV, ((700, 1000), (710, 1000)), [750] * 12)],
    "I03": [rules_t.i03(rules_t.TOP_CUR, rules_t.TOP_PREV),
            rules_t.i03([40] * 10 + [30, 20], [39] * 10 + [30, 20])],
    "I06": [rules_t.reasons({"x": 300, "y": 200}, {"x": 150, "y": 200}),
            rules_t.reasons({"x": 150, "y": 150, "z": 150}, {"x": 100, "y": 100, "z": 100})],
    "I07": [rules_t.take({"a": (20, 200), "b": (160, 800)}, {"a": (80, 800), "b": (40, 200)}),
            rules_t.take({"a": (60, 500), "b": (110, 500)}, {"a": (50, 500), "b": (100, 500)})],
}  # fmt: skip


@pytest.mark.parametrize("rule", sorted(UNAFFECTED))
@pytest.mark.parametrize("pair", [MONTH, QUARTER])
def test_i02_i03_i06_i07_are_identical_under_version_1_and_2(rule: str, pair: PeriodPair) -> None:
    for inputs in UNAFFECTED[rule]:
        a, b = at(V1, rule, pair, inputs), at(V2, rule, pair, inputs)
        assert (a.status, a.reason, a.measures) == (b.status, b.reason, b.measures)
        if a.insight is not None:
            assert b.insight is not None
            assert [s.text for s in a.insight.statements] == [s.text for s in b.insight.statements]
            assert a.insight.id != b.insight.id  # the version is part of the id
