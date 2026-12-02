"""Phase 7D analysis operations against hand-computed values (no database)."""

from __future__ import annotations

import ast
from datetime import date
from decimal import Decimal, localcontext
from pathlib import Path

import pytest

from mgip.agent.analysis import ops
from mgip.agent.analysis.evidence import (
    PRECISION,
    AnalysisError,
    Period,
    divide,
    evidence_id,
    format_value,
    safe_text,
    to_decimal,
)
from tests.unit.agent.analysis_fixtures import D, bundle, month, result, total


def q(a: object, b: object) -> Decimal:
    """Exact reference division at the analysis precision (50 digits)."""
    with localcontext(PRECISION):
        return Decimal(str(a)) / Decimal(str(b))


CUR = {"period_start": date(2025, 1, 1), "period_end": date(2025, 12, 31)}
PREV = {"period_start": date(2024, 1, 1), "period_end": date(2024, 12, 31)}


# ------------------------------------------------------------------ numbers and formatting
@pytest.mark.parametrize(
    ("value", "unit", "fmt", "signed", "expected"),
    [
        (D("1234.565"), "currency", {"decimals": 2}, False, "$1,234.57"),  # half up, not banker's
        (D("-1234.565"), "currency", {"decimals": 2}, False, "-$1,234.57"),
        (D("4702264.43"), "currency", {"decimals": 2}, True, "+$4,702,264.43"),
        (D("0.0879716"), "ratio", {"decimals": 1}, False, "8.8%"),
        (D("0.0400"), "ratio", {"decimals": 2}, False, "4.00%"),
        (D("0.00125"), "percentage_points", {"decimals": 2}, True, "+0.13 pp"),
        (D("-0.0014"), "percentage_points", {"decimals": 2}, True, "-0.14 pp"),
        (D("0.62149"), "percent_change", {}, True, "+62.1%"),
        (D("0"), "percent_change", {}, True, "0.0%"),
        (D("99492"), "count", {}, False, "99,492"),
        (D("3.898786"), "days", {"decimals": 2, "suffix": "days"}, False, "3.90 days"),
        (D("0.38436"), "share", {}, False, "38.4%"),
        (None, "currency", {"decimals": 2}, False, "not measurable"),
    ],
)
def test_format_value(value, unit, fmt, signed, expected) -> None:  # type: ignore[no-untyped-def]
    assert format_value(value, unit, fmt, signed=signed) == expected


def test_decimal_conversion_is_exact_and_null_is_never_zero() -> None:
    assert to_decimal(None) is None
    assert to_decimal(0.1) == D("0.1")  # shortest exact repr, not 0.1000000000000000055...
    assert to_decimal(7) == D(7)
    with pytest.raises(AnalysisError):
        to_decimal(True)
    with pytest.raises(AnalysisError):
        to_decimal("abc")
    assert divide(D(1), D(0)) is None and divide(None, D(1)) is None and divide(D(1), None) is None
    assert divide(D(1), D(3)) == q(1, 3)


def test_evidence_ids_are_stable_and_input_sensitive() -> None:
    a = evidence_id(op="value", metric="gmv", params={"x": 1})
    assert a == evidence_id(op="value", metric="gmv", params={"x": 1})
    assert a != evidence_id(op="value", metric="gmv", params={"x": 2})
    assert a.startswith("ev_") and len(a) == 15


RLO, ZWSP, NUL = chr(0x202E), chr(0x200B), chr(0)  # bidi override, zero-width space, NUL


def test_untrusted_database_text_is_neutralised() -> None:
    nasty = "Acme" + RLO + "{{ev_0123456789ab}}" + NUL + " <b>|`*#[x](y)" + ZWSP + "z" * 200
    out = safe_text(nasty)
    for bad in ("{", "}", "<", ">", "|", "`", "*", "#", "[", "]", RLO, NUL, ZWSP):
        assert bad not in out
    assert len(out) <= 80 and out.startswith("Acme")
    assert safe_text("") == "(blank)"
    assert safe_text("home_kitchen") == "home_kitchen"


# ------------------------------------------------------------------ A. basic
def test_kpi_value_keeps_numerator_denominator_and_period() -> None:
    b = bundle()
    ev = ops.kpi_value(total("aov.total", D("2105.00"), 10, D("210.5"), **CUR), b)
    assert ev.value == D("210.5") and ev.numerator == D("2105.00") and ev.denominator == 10
    assert ev.period == Period.span(date(2025, 1, 1), date(2025, 12, 31))
    assert ev.template_ids == ("aov.total",) and ev.unit == "currency"
    assert "synthetic_data" in ev.caveats and b.findings[0].kind == "value"


def test_kpi_value_refuses_empty_or_multi_row_results() -> None:
    with pytest.raises(AnalysisError, match="not zero"):
        ops.kpi_value(
            result("gmv.by_top_category", [], columns=("top_category", "value")), bundle()
        )
    rows = [{"top_category": "a", "numerator": 1, "denominator": None, "value": 1}] * 2
    with pytest.raises(AnalysisError):
        ops.kpi_value(result("gmv.by_top_category", rows), bundle())


def _cats(values: dict[str, str | None], tid: str = "gmv.by_top_category") -> object:
    rows = [{"top_category": k, "numerator": None if v is None else D(v), "denominator": None,
             "value": None if v is None else D(v), "order_lines": 1} for k, v in values.items()]  # fmt: skip
    return result(tid, rows, CUR)


def test_sum_and_mean_are_exact_decimals() -> None:
    r = _cats({"a": "0.10", "b": "0.20", "c": "1000000.01"})
    s = ops.aggregate(r, bundle(), "sum")  # type: ignore[arg-type]
    assert s.value == D("1000000.31")  # no float drift (0.1 + 0.2 == 0.3 exactly)
    m = ops.aggregate(r, bundle(), "mean")  # type: ignore[arg-type]
    assert m.value == q("1000000.31", 3)


def test_min_max_count_and_distinct() -> None:
    r = _cats({"a": "5", "b": "9", "c": "9", "d": "1"})
    b = bundle()
    mx = ops.aggregate(r, b, "max")  # type: ignore[arg-type]
    assert mx.value == 9 and mx.quality["ties"] == 2 and mx.subject_label == "b"
    assert ops.aggregate(r, b, "min").subject_label == "d"  # type: ignore[arg-type]
    assert ops.aggregate(r, b, "count").value == 4  # type: ignore[arg-type]
    assert ops.aggregate(r, b, "count_distinct", "top_category").value == 4  # type: ignore[arg-type]
    with pytest.raises(AnalysisError):
        ops.aggregate(r, b, "count_distinct", "value")  # type: ignore[arg-type]


def test_null_rows_are_excluded_and_flagged_never_zero() -> None:
    r = _cats({"a": "5", "b": None, "c": "7"})
    ev = ops.aggregate(r, bundle(), "sum")  # type: ignore[arg-type]
    assert ev.value == 12 and ev.quality["excluded_rows"] == 1 and "excluded_rows" in ev.caveats
    # a plain mean would have been 4 if NULL were 0; it must be 6
    assert ops.aggregate(r, bundle(), "mean").value == 6  # type: ignore[arg-type]


def _rate_rows(rows: list[tuple[str, int | None, int | None]]) -> object:
    return result(
        "return_rate.by_top_category",
        [{"top_category": k, "numerator": n, "denominator": d,
          "value": None if n is None or d in (None, 0) else D(n) / D(d)} for k, n, d in rows],  # type: ignore[arg-type]
        CUR,
    )  # fmt: skip


def test_rates_are_pooled_never_averaged_or_summed() -> None:
    r = _rate_rows([("a", 1, 2), ("b", 99, 100)])
    pooled = ops.pooled_ratio(r, bundle())  # type: ignore[arg-type]
    assert pooled.value == q(100, 102)  # not (0.5 + 0.99) / 2
    assert (
        pooled.numerator == 100 and pooled.denominator == 102 and "pooled_ratio" in pooled.caveats
    )
    for how in ("sum", "mean"):
        with pytest.raises(AnalysisError, match="pooled"):
            ops.aggregate(r, bundle(), how)  # type: ignore[arg-type]


def test_pooled_ratio_zero_denominator_and_suppressed_rows() -> None:
    assert ops.pooled_ratio(_rate_rows([("a", 0, 0)]), bundle()).value is None  # type: ignore[arg-type]
    ev = ops.pooled_ratio(_rate_rows([("a", 3, 4), ("b", None, None)]), bundle())  # type: ignore[arg-type]
    assert ev.value == D("0.75") and ev.quality["excluded_rows"] == 1


def test_pooling_a_sum_is_refused_and_shared_denominator_is_respected() -> None:
    with pytest.raises(AnalysisError, match="sum"):
        ops.pooled_ratio(_cats({"a": "1"}), bundle())  # type: ignore[arg-type]
    rows = [
        {"cancellation_reason": "x", "numerator": 3, "denominator": 100, "value": D("0.03"), "includes_seller_fault": False},
        {"cancellation_reason": "y", "numerator": 2, "denominator": 100, "value": D("0.02"), "includes_seller_fault": True},
    ]  # fmt: skip
    r = result("cancellation_rate.by_cancellation_reason", rows, CUR)
    ev = ops.pooled_ratio(r, bundle())
    assert ev.value == D("0.05") and ev.denominator == 100  # 5 / 100, not 5 / 200
    assert ops.aggregate(r, bundle(), "sum").value == D("0.05")


def test_partial_seller_lists_refuse_whole_list_aggregates() -> None:
    rows = [{"seller_id": i, "seller_name": f"S{i}", "numerator": D(v), "denominator": None,
             "value": D(v), "order_lines": 5, "sellers_in_scope": 50} for i, v in ((1, 9), (2, 7))]  # fmt: skip
    r = result("gmv.by_seller", rows, CUR | {"limit": 2, "sort": "highest"})
    with pytest.raises(AnalysisError, match="partial"):
        ops.aggregate(r, bundle(), "sum")
    with pytest.raises(AnalysisError, match="min"):
        ops.aggregate(r, bundle(), "min")
    assert ops.aggregate(r, bundle(), "max").value == 9  # the max of a top list is the max


# ------------------------------------------------------------------ B. periods
@pytest.mark.parametrize(
    ("cur", "prev", "abs_", "rel", "direction"),
    [
        ("150", "100", "50", "0.5", "increase"),
        ("80", "100", "-20", "-0.2", "decrease"),
        ("100", "100", "0", "0", "unchanged"),
        ("10", "-20", "30", "1.5", "increase"),  # relative change uses |previous|
    ],
)
def test_period_comparison(cur: str, prev: str, abs_: str, rel: str, direction: str) -> None:
    b = bundle()
    c = ops.kpi_value(total("nmv.total", D(cur), None, D(cur), **CUR), b)
    p = ops.kpi_value(total("nmv.total", D(prev), None, D(prev), **PREV), b)
    comp = ops.compare(c, p, b)
    assert comp.absolute.value == D(abs_) and comp.relative.value == D(rel)
    assert comp.direction == direction and comp.absolute.unit == "currency"
    assert comp.absolute.period and comp.absolute.period.label.endswith("2025-12-31")


def test_comparison_with_zero_or_missing_previous() -> None:
    b = bundle()
    c = ops.kpi_value(total("nmv.total", D(5), None, D(5), **CUR), b)
    z = ops.kpi_value(total("nmv.total", D(0), None, D(0), **PREV), b)
    comp = ops.compare(c, z, b)
    assert comp.absolute.value == 5 and comp.relative.value is None
    assert comp.absolute.quality["previous_is_zero"]
    n = ops.kpi_value(total("aov.total", D(0), 0, None, **PREV), b)
    a = ops.kpi_value(total("aov.total", D(10), 1, D(10), **CUR), b)
    comp = ops.compare(a, n, b)
    assert comp.absolute.value is None and comp.direction == "undetermined"


def test_rate_changes_are_percentage_points_and_assessed_by_kpi_direction() -> None:
    b = bundle()
    c = ops.kpi_value(total("cancellation_rate.total", 4, 100, D("0.04"), **CUR), b)
    p = ops.kpi_value(total("cancellation_rate.total", 5, 100, D("0.05"), **PREV), b)
    comp = ops.compare(c, p, b)
    assert comp.absolute.unit == "percentage_points" and comp.absolute.value == D("-0.01")
    assert comp.relative.value == D("-0.2")
    assert comp.absolute.assessment == "improvement"  # lower is better for cancellations
    with pytest.raises(AnalysisError):
        ops.compare(c, ops.kpi_value(total("gmv.total", 1, None, D(1), **PREV), b), b)


def _monthly(tid: str, rows: list[tuple[date, str | None, str | None, str | None]]) -> object:
    return result(
        tid,
        [{"month_start": m, "numerator": None if n is None else D(n),
          "denominator": None if d is None else D(d), "value": None if v is None else D(v)}
         for m, n, d, v in rows],
        {"month_from": rows[0][0], "month_to": rows[-1][0]},
    )  # fmt: skip


def test_monthly_trend_with_a_missing_month_is_never_zero_filled() -> None:
    r = _monthly("gmv.monthly", [(month(2024, 1), "10", None, "10"), (month(2024, 2), "12", None, "12"),
                                 (month(2024, 4), "9", None, "9"), (month(2024, 5), "9", None, "9")])  # fmt: skip
    b = bundle()
    t = ops.trend(r, b)  # type: ignore[arg-type]
    assert t.missing == ["2024-03"]
    assert [c.direction for c in t.changes] == ["increase", "unchanged"]  # no Feb->Apr change
    assert t.counts["undetermined"].value == 1
    assert t.overall and t.overall.absolute.value == -1
    assert t.largest_increase and t.largest_increase.value == 2 and t.largest_decrease is None
    assert "missing_periods" in t.points[0].caveats


def test_quarterly_trend_sums_and_pools_correctly() -> None:
    rows = [(month(2024, m), str(m), None, str(m)) for m in (1, 2, 3, 4, 5)]
    t = ops.trend(_monthly("gmv.monthly", rows), bundle(), "quarter")  # type: ignore[arg-type]
    assert [p.value for p in t.points] == [D(6), D(9)]
    assert t.points[1].quality["incomplete_period"] and "incomplete_period" in t.points[1].caveats
    rate_rows = [(month(2024, 1), "1", "2", "0.5"), (month(2024, 2), "99", "100", "0.99"),
                 (month(2024, 3), "0", "0", None), (month(2024, 4), "3", "4", "0.75")]  # fmt: skip
    t = ops.trend(_monthly("return_rate.monthly", rate_rows), bundle(), "quarter")  # type: ignore[arg-type]
    assert t.points[0].value == q(100, 102) and t.points[0].operation == "quarter_pooled"
    assert t.changes[0].absolute.unit == "percentage_points"


def test_trend_refusals() -> None:
    with pytest.raises(AnalysisError, match="empty"):
        ops.trend(result("gmv.monthly", [], columns=("month_start", "value")), bundle())
    rows = [(month(2024, 1), "1", None, "1")]
    with pytest.raises(AnalysisError, match="truncated"):
        r = _monthly("gmv.monthly", rows)
        r.metadata["truncated"] = True  # type: ignore[attr-defined]
        ops.trend(r, bundle())  # type: ignore[arg-type]
    with pytest.raises(AnalysisError, match="single time series"):
        ops.trend(_cats({"a": "1"}), bundle())  # type: ignore[arg-type]


def test_negative_growth_flat_and_positive() -> None:
    rows = [(month(2024, 1), "10", None, "10"), (month(2024, 2), "5", None, "5"),
            (month(2024, 3), "5", None, "5"), (month(2024, 4), "20", None, "20")]  # fmt: skip
    t = ops.trend(_monthly("nmv.monthly", rows), bundle())  # type: ignore[arg-type]
    assert [c.direction for c in t.changes] == ["decrease", "unchanged", "increase"]
    assert t.changes[0].relative.value == D("-0.5") and t.changes[2].relative.value == 3
    assert t.largest_decrease and t.largest_decrease.value == -5


# ------------------------------------------------------------------ C. ranking and contribution
def test_top_and_bottom_n_with_competition_ranking_and_ties() -> None:
    r = _cats({"a": "5", "b": "9", "c": "9", "d": "1", "e": "7"})
    top = ops.rank(r, bundle(), 2)  # type: ignore[arg-type]
    assert [(e.rank, e.subject_label) for e in top] == [(1, "b"), (1, "c")]
    top3 = ops.rank(r, bundle(), 3)  # type: ignore[arg-type]
    assert [e.rank for e in top3] == [1, 1, 3]
    bottom = ops.rank(r, bundle(), 2, "bottom")  # type: ignore[arg-type]
    assert [(e.rank, e.subject_label) for e in bottom] == [(1, "d"), (2, "a")]
    tie_cut = ops.rank(_cats({"a": "1", "b": "2", "c": "2"}), bundle(), 2)  # type: ignore[arg-type]
    assert len(tie_cut) == 2
    cut = ops.rank(_cats({"a": "3", "b": "2", "c": "2"}), bundle(), 2)  # type: ignore[arg-type]
    assert [e.rank for e in cut] == [1, 2, 2]  # ties at the cut-off are kept


def test_ranking_excludes_nulls_and_respects_partial_lists() -> None:
    r = _cats({"a": None, "b": "2"})
    ranked = ops.rank(r, bundle(), 5)  # type: ignore[arg-type]
    assert [e.subject_label for e in ranked] == ["b"] and ranked[0].quality["excluded_rows"] == 1
    rows = [{"seller_id": 1, "seller_name": "S", "numerator": 1, "denominator": None, "value": D(9),
             "order_lines": 1, "sellers_in_scope": 9}]  # fmt: skip
    partial = result("gmv.by_seller", rows, CUR | {"limit": 1, "sort": "highest"})
    with pytest.raises(AnalysisError, match="lowest"):
        ops.rank(partial, bundle(), 1, "bottom")
    assert "partial_list" in ops.rank(partial, bundle(), 1)[0].caveats
    with pytest.raises(AnalysisError):
        ops.rank(r, bundle(), 0)  # type: ignore[arg-type]


def test_contribution_shares_and_cumulative_are_exact() -> None:
    c = ops.contribution(_cats({"a": "50", "b": "30", "c": "20"}), bundle())  # type: ignore[arg-type]
    assert [x.share.value for x in c] == [D("0.5"), D("0.3"), D("0.2")]
    assert [x.cumulative.value for x in c] == [D("0.5"), D("0.8"), D(1)]
    assert "measured_not_causal" in c[0].share.caveats


def test_contribution_of_a_rate_uses_pooled_components_only() -> None:
    r = _rate_rows([("a", 30, 100), ("b", 10, 300)])
    with pytest.raises(AnalysisError, match="not additive"):
        ops.contribution(r, bundle())  # type: ignore[arg-type]
    num = ops.contribution(r, bundle(), "numerator")  # type: ignore[arg-type]
    assert [x.share.value for x in num] == [D("0.75"), D("0.25")]
    den = ops.contribution(r, bundle(), "denominator")  # type: ignore[arg-type]
    assert den[0].subject if False else den[0].share.value == D("0.75")
    assert den[0].part.unit == "count"


def test_contribution_partial_list_needs_total_and_derives_all_others() -> None:
    rows = [{"seller_id": 1, "seller_name": "S1", "numerator": D(60), "denominator": None, "value": D(60),
             "order_lines": 1, "sellers_in_scope": 3}]  # fmt: skip
    partial = result("gmv.by_seller", rows, CUR | {"limit": 1, "sort": "highest"})
    with pytest.raises(AnalysisError, match="total"):
        ops.contribution(partial, bundle())
    b = bundle()
    t = ops.kpi_value(total("gmv.total", D(100), None, D(100), **CUR), b)
    c = ops.contribution(partial, b, total=t)
    assert [x.share.value for x in c] == [D("0.6"), D("0.4")]
    assert c[1].part.subject_label == "all other sellers"


def test_contribution_zero_total_negative_parts_and_reconciliation() -> None:
    zero = ops.contribution(_cats({"a": "5", "b": "-5"}, "nmv.by_top_category"), bundle())  # type: ignore[arg-type]
    assert all(x.share.value is None for x in zero)
    assert zero[0].share.quality["total_is_zero"] and zero[0].share.quality["negative_parts"]
    b = bundle()
    t = ops.kpi_value(total("gmv.total", D(11), None, D(11), **CUR), b)
    c = ops.contribution(_cats({"a": "5", "b": "5"}), b, total=t)  # type: ignore[arg-type]
    assert c[0].share.quality["reconciliation_difference"] == "1"


# ------------------------------------------------------------------ security
def test_analysis_layer_never_imports_database_access() -> None:
    root = Path(ops.__file__).resolve().parents[1]
    files = [*(root / "analysis").glob("*.py"), root / "verify.py", root / "compose.py"]
    banned = ("sqlalchemy", "psycopg", "mgip.db", "mgip.agent.sql.executor")
    for f in files:
        tree = ast.parse(f.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            names = []
            if isinstance(node, ast.Import):
                names = [a.name for a in node.names]
            elif isinstance(node, ast.ImportFrom) and node.module:
                names = [node.module]
            for n in names:
                assert not n.startswith(banned), f"{f.name} imports {n}"
