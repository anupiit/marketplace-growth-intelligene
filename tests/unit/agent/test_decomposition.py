"""Phase 7D explain-change decomposition against hand-computed and Fraction-exact values."""

from __future__ import annotations

from datetime import date
from decimal import Decimal
from fractions import Fraction

import pytest

from mgip.agent.analysis import ops
from mgip.agent.analysis.decomposition import explain_change
from mgip.agent.analysis.evidence import AnalysisError
from tests.unit.agent.analysis_fixtures import D, bundle, result, total

CUR = {"period_start": date(2025, 1, 1), "period_end": date(2025, 12, 31)}
PREV = {"period_start": date(2024, 1, 1), "period_end": date(2024, 12, 31)}
TOL = Decimal("1e-40")


def cats(
    values: dict[str, str], params: dict[str, object], tid: str = "gmv.by_top_category"
) -> object:
    return result(
        tid,
        [{"top_category": k, "numerator": D(v), "denominator": None, "value": D(v), "order_lines": 1}
         for k, v in values.items()],
        params,
    )  # fmt: skip


def test_additive_change_by_category_is_exact() -> None:
    b = bundle()
    d = explain_change(
        cats({"a": "100.10", "b": "50", "c": "10"}, CUR),  # type: ignore[arg-type]
        cats({"a": "80", "b": "60.05", "c": "10"}, PREV),  # type: ignore[arg-type]
        b,
    )
    assert d.method == "additive"
    assert d.total_change.value == D("10.05")  # 160.10 - 150.05
    by = {s.subject: s.change.value for s in d.segments}
    assert by == {(("top_category", "a"),): D("20.10"), (("top_category", "b"),): D("-10.05"),
                  (("top_category", "c"),): D(0)}  # fmt: skip
    assert d.reconciliation_difference == 0
    a = next(s for s in d.segments if s.subject == (("top_category", "a"),))
    assert a.share_of_change.value == D("20.10") / D("10.05")
    assert "measured_not_causal" in d.total_change.caveats
    assert d.segments[0].subject == (("top_category", "a"),)  # largest absolute change first


def test_segment_absent_in_one_period_counts_as_zero_and_is_flagged() -> None:
    d = explain_change(cats({"a": "5", "new": "3"}, CUR), cats({"a": "5"}, PREV), bundle())  # type: ignore[arg-type]
    assert (
        d.total_change.value == 3 and d.total_change.quality["segments_absent_in_one_period"] == 1
    )


def test_top_segments_plus_residual_add_up() -> None:
    d = explain_change(
        cats({"a": "10", "b": "20", "c": "30", "d": "40"}, CUR),  # type: ignore[arg-type]
        cats({"a": "11", "b": "15", "c": "30", "d": "10"}, PREV),  # type: ignore[arg-type]
        bundle(),
        top=2,
    )
    assert [s.change.value for s in d.segments] == [D(30), D(5)]
    assert d.residual is not None and d.residual.value == D(-1)  # a: -1, c: 0
    assert d.residual.subject_label == "all other segments" and d.reconciliation_difference == 0


def _sellers(values: dict[int, str], params: dict[str, object], in_scope: int) -> object:
    return result(
        "nmv.by_seller",
        [{"seller_id": k, "seller_name": f"S{k}", "numerator": D(v), "denominator": None,
          "value": D(v), "order_lines": 1, "sellers_in_scope": in_scope} for k, v in values.items()],
        params | {"limit": len(values), "sort": "highest"},
    )  # fmt: skip


def test_partial_seller_lists_need_totals_and_derive_all_other_sellers() -> None:
    cur, prev = _sellers({1: "50", 2: "40"}, CUR, 10), _sellers({1: "30", 3: "35"}, PREV, 10)
    with pytest.raises(AnalysisError, match="totals"):
        explain_change(cur, prev, bundle())  # type: ignore[arg-type]
    b = bundle()
    t1 = ops.kpi_value(total("nmv.total", D(200), None, D(200), **CUR), b)
    t0 = ops.kpi_value(total("nmv.total", D(150), None, D(150), **PREV), b)
    d = explain_change(cur, prev, b, current_total=t1, previous_total=t0)  # type: ignore[arg-type]
    assert d.total_change.value == 50
    assert [
        (s.subject_label if False else s.change.subject_label, s.change.value) for s in d.segments
    ] == [("S1 (seller 1)", D(20))]  # only seller 1 is in both lists
    assert d.residual is not None and d.residual.value == 30
    assert d.residual.subject_label == "all other sellers" and "partial_list" in d.residual.caveats
    assert d.reconciliation_difference == 0


def test_cancellation_change_by_reason_uses_the_shared_denominator() -> None:
    def reasons(rows: dict[str, int], placed: int, params: dict[str, object]) -> object:
        return result(
            "cancellation_rate.by_cancellation_reason",
            [{"cancellation_reason": k, "numerator": n, "denominator": placed,
              "value": D(n) / D(placed), "includes_seller_fault": False} for k, n in rows.items()],
            params,
        )  # fmt: skip

    d = explain_change(
        reasons({"x": 6, "y": 2}, 100, CUR),
        reasons({"x": 3, "y": 2}, 100, PREV),
        bundle(),  # type: ignore[arg-type]
    )
    assert d.method == "additive" and d.total_change.value == D("0.03")
    assert d.total_change.unit == "percentage_points"
    assert {s.change.subject_label: s.change.value for s in d.segments} == {
        "x": D("0.03"),
        "y": D(0),
    }


def carriers(rows: dict[str, tuple[int, int]], params: dict[str, object]) -> object:
    return result(
        "on_time_delivery_rate.by_carrier",
        [{"carrier": k, "numerator": n, "denominator": dd, "value": D(n) / D(dd) if dd else None}
         for k, (n, dd) in rows.items()],
        params,
    )  # fmt: skip


def _oracle(
    c1: dict[str, tuple[int, int]], c0: dict[str, tuple[int, int]]
) -> dict[str, tuple[Fraction, Fraction]]:
    """Independent exact midpoint mix/rate decomposition with Fractions."""
    n1, d1 = sum(n for n, _ in c1.values()), sum(d for _, d in c1.values())
    n0, d0 = sum(n for n, _ in c0.values()), sum(d for _, d in c0.values())
    out = {}
    for k in set(c1) | set(c0):
        a1, b1 = c1.get(k, (0, 0))
        a0, b0 = c0.get(k, (0, 0))
        w1, w0 = Fraction(b1, d1), Fraction(b0, d0)
        r1 = Fraction(a1, b1) if b1 else None
        r0 = Fraction(a0, b0) if b0 else None
        r1 = r0 if r1 is None else r1
        r0 = r1 if r0 is None else r0
        out[k] = ((w1 - w0) * (r0 + r1) / 2, (r1 - r0) * (w0 + w1) / 2)  # type: ignore[operator]
    assert Fraction(n1, d1) - Fraction(n0, d0) == sum(m + r for m, r in out.values())
    return out


def test_rate_change_by_carrier_matches_an_exact_fraction_oracle() -> None:
    c0 = {"a": (80, 100), "b": (10, 100)}
    c1 = {"a": (90, 100), "b": (30, 300)}
    d = explain_change(carriers(c1, CUR), carriers(c0, PREV), bundle())  # type: ignore[arg-type]
    assert d.method == "rate_mix"
    # R0 = 90/200 = 0.45, R1 = 120/400 = 0.30
    assert d.previous_value.value == D("0.45") and d.current_value.value == D("0.3")
    assert d.total_change.value == D("-0.15") and d.total_change.unit == "percentage_points"
    oracle = _oracle(c1, c0)
    for s in d.segments:
        mix, rate = oracle[s.subject[0][1]]
        assert s.mix is not None and s.rate is not None
        assert abs(s.mix.value - Decimal(mix.numerator) / Decimal(mix.denominator)) < TOL  # type: ignore[operator]
        assert abs(s.rate.value - Decimal(rate.numerator) / Decimal(rate.denominator)) < TOL  # type: ignore[operator]
        assert s.change.value == s.mix.value + s.rate.value  # type: ignore[operator]
    assert abs(d.reconciliation_difference) < TOL
    assert (
        "pooled_ratio" in d.total_change.caveats and "measured_not_causal" in d.total_change.caveats
    )


def test_rate_segment_in_one_period_only_has_no_rate_component() -> None:
    d = explain_change(
        carriers({"a": (8, 10), "new": (5, 10)}, CUR),
        carriers({"a": (8, 10)}, PREV),
        bundle(),  # type: ignore[arg-type]
    )
    new = next(s for s in d.segments if s.subject == (("carrier", "new"),))
    assert new.rate is not None and new.rate.value == 0
    assert d.total_change.value == D("-0.15")  # 13/20 - 8/10
    assert abs(d.reconciliation_difference) < TOL


@pytest.mark.parametrize(
    ("cur", "prev", "match"),
    [
        (carriers({"a": (1, 2)}, CUR), carriers({"a": (1, 2)}, CUR), "same period"),
        (carriers({"a": (1, 2)}, CUR), cats({"a": "1"}, PREV), "same template"),
        (
            carriers({"a": (1, 2)}, CUR | {"seller_id": 5}),
            carriers({"a": (1, 2)}, PREV),
            "same filters",
        ),
    ],
)
def test_invalid_pairs_are_refused(cur: object, prev: object, match: str) -> None:
    with pytest.raises(AnalysisError, match=match):
        explain_change(cur, prev, bundle())  # type: ignore[arg-type]


def test_suppressed_or_empty_populations_are_refused_not_zero_filled() -> None:
    suppressed = result(
        "on_time_delivery_rate.by_carrier",
        [{"carrier": "a", "numerator": None, "denominator": None, "value": None}],
        CUR,
    )
    with pytest.raises(AnalysisError, match="suppressed"):
        explain_change(suppressed, carriers({"a": (1, 2)}, PREV), bundle())  # type: ignore[arg-type]
    with pytest.raises(AnalysisError, match="population"):
        explain_change(carriers({"a": (0, 0)}, CUR), carriers({"a": (1, 2)}, PREV), bundle())  # type: ignore[arg-type]
