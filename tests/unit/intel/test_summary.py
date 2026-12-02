"""Phase 9E business performance summary: deterministic assembly of verified answers to approved
questions, with 9B insights, 9C diagnoses and 9D follow-ups. No database, no LLM."""

from __future__ import annotations

import ast
from datetime import date
from decimal import Decimal
from pathlib import Path
from typing import Any

import pytest

from mgip.agent.errors import AgentError, ErrorCode
from mgip.agent.graph.intent import Plan, resolve
from mgip.agent.intel.followups import plan_id
from mgip.agent.intel.model import PeriodPair
from mgip.agent.intel.summary import (
    EXECUTIVE_PER_SECTION,
    FOLLOW_UPS_PER_SECTION,
    SECTIONS,
    BusinessSummary,
    SummaryPeriodError,
    SummaryService,
    check_pair,
    summary_pair,
)
from mgip.agent.semantic.service import TemplateResult
from mgip.agent.verify import CAUSAL
from tests.unit.agent.analysis_fixtures import layer, result
from tests.unit.app.fakes import FakeRunner
from tests.unit.intel.fixtures import PAIR

W = (date(2023, 1, 1), date(2026, 1, 1))  # data end exclusive
INTEL_DIR = Path(__file__).resolve().parents[3] / "src" / "mgip" / "agent" / "intel"
D = Decimal


class Scripted:
    """FakeRunner, with chosen (template, period start) results replaced, emptied or failing."""

    def __init__(self, rows: dict[tuple[str, str], list[dict[str, Any]]] | None = None,
                 fail: set[str] | None = None, empty: set[tuple[str, str]] | None = None,
                 base: Any = None) -> None:  # fmt: skip
        self.rows, self.fail, self.empty = rows or {}, fail or set(), empty or set()
        self.base = base or FakeRunner()
        self.calls: list[tuple[str, dict[str, Any]]] = []

    def __call__(self, template_id: str, params: dict[str, Any]) -> TemplateResult:
        self.calls.append((template_id, dict(params)))
        start = str(params.get("period_start") or params.get("month_from")
                    or params.get("cohort_from") or params.get("snapshot_date"))  # fmt: skip
        if template_id in self.fail:
            raise AgentError(ErrorCode.E_DB_TIMEOUT, "timeout")
        if (template_id, start) in self.empty:
            return result(template_id, [], params)
        if (template_id, start) in self.rows:
            return result(template_id, self.rows[(template_id, start)], params)
        return self.base(template_id, params)


def total(value: Any, den: Any = None, **extra: Any) -> list[dict[str, Any]]:
    v = D(str(value))
    row = {"numerator": v, "denominator": None if den is None else D(den),
           "value": v if den is None else v / D(den)}  # fmt: skip
    return [row | extra]


def build(runner: Any = None, pair: PeriodPair = PAIR, **kw: Any) -> BusinessSummary:
    return SummaryService(layer()).build(pair, runner or FakeRunner(), W, **kw)


def lines(s: BusinessSummary) -> dict[str, Any]:
    return {x.kpi: x for sec in s.sections for x in sec.lines}


# ---------------------------------------------------------------------------- sections
def test_six_sections_use_only_approved_kpis_and_every_value_is_a_verified_answer() -> None:
    assert [x.id for x in SECTIONS] == ["revenue", "customers", "sellers", "funnel", "operations",
                                        "delivery"]  # fmt: skip
    for spec in SECTIONS:
        assert set(spec.kpis) <= set(layer().kpi_ids), spec.id
        for item, _ in spec.unavailable:  # documented gaps are never catalog KPIs
            assert layer().find_kpi(item.lower()) is None, item
    runner = Scripted()
    s = build(runner)
    assert len(s.sections) == 6
    for sec in s.sections:
        assert sec.lines, sec.spec.id
        for x in sec.lines:
            assert x.status == "compared", (x.kpi, x.reason)
            assert x.answer is not None and x.answer.verification.ok, x.kpi
            assert x.plan is not None and isinstance(resolve(x.proposal, layer()), Plan)
        for b in sec.breakdowns:
            assert b.answer is None or b.answer.verification.ok
    assert {t for t, _ in runner.calls} <= set(layer().templates)  # approved templates only


def test_each_kpi_line_equals_the_analysts_own_answer_to_the_same_question() -> None:
    from mgip.app.services.backend import offline_gateway  # noqa: PLC0415
    from mgip.eval.runner import EvalAnalyst, bundle_view  # noqa: PLC0415
    from tests.unit.app.fakes import WINDOW  # noqa: PLC0415

    s = build()
    for x in lines(s).values():
        a = EvalAnalyst(layer=layer(), gateway=offline_gateway(x.proposal), runner=FakeRunner(),
                        dataset=lambda: WINDOW)  # fmt: skip
        resp = a.ask("q")
        assert resp.outcome == "answered", x.kpi
        assert resp.answer.direct_answer == x.answer.direct_answer, x.kpi
        assert bundle_view(a.last_bundle) == bundle_view(x.bundle), x.kpi  # no new arithmetic


def test_the_snapshot_kpi_uses_the_snapshot_after_each_period_and_cohorts_use_month_one() -> None:
    s = build()
    sd = lines(s)["seller_defect_rate"].plan
    assert [c.params["snapshot_date"] for c in sd.calls] == ["2026-01-01", "2025-01-01"]
    assert lines(s)["cohort_retention_rate"].proposal.months_since_first_order == 1


# ---------------------------------------------------------------------------- periods
def test_period_pairs_and_validation() -> None:
    q3 = summary_pair(date(2025, 7, 1), date(2025, 9, 30))
    assert (q3.previous_start, q3.previous_end) == (date(2024, 7, 1), date(2024, 9, 30))
    pre = summary_pair(date(2025, 7, 1), date(2025, 9, 30), "preceding")
    assert (pre.previous_start, pre.previous_end) == (date(2025, 4, 1), date(2025, 6, 30))
    feb = summary_pair(date(2024, 2, 1), date(2024, 2, 29))
    assert feb.previous_end == date(2023, 2, 28)
    with pytest.raises(SummaryPeriodError, match="whole calendar months"):
        summary_pair(date(2025, 7, 5), date(2025, 9, 30))
    with pytest.raises(SummaryPeriodError, match="incomplete"):
        check_pair(summary_pair(date(2025, 10, 1), date(2025, 12, 31)),
                   (date(2023, 1, 1), date(2025, 12, 15)))  # fmt: skip
    with pytest.raises(SummaryPeriodError, match="before the data window"):
        check_pair(summary_pair(date(2022, 1, 1), date(2022, 12, 31)), W)
    assert check_pair(PAIR, W) is True
    assert check_pair(summary_pair(date(2023, 1, 1), date(2023, 12, 31)), W) is False


def test_without_a_comparison_period_values_are_current_only_never_zero_changes() -> None:
    runner = Scripted()
    s = build(runner, summary_pair(date(2023, 1, 1), date(2023, 12, 31)))
    assert s.comparison_available is False and s.status == "partial"
    assert s.insight_report is None and s.executive == []
    for x in lines(s).values():
        assert x.status in ("current_only", "not_measurable", "unavailable"), x.kpi
        assert x.change_id is None and x.previous_id is None
    assert all(not p.get("period_start", "9").startswith("2022") for _, p in runner.calls)
    assert "No comparison period" in s.to_markdown()
    assert any("Insights need two periods" in x for x in s.limitations)


def test_missing_previous_period_rows_and_failed_queries_are_unavailable_not_zero() -> None:
    runner = Scripted(empty={("gmv.total", "2024-01-01")}, fail={"aov.total"})
    s = build(runner)
    gmv, aov = lines(s)["gmv"], lines(s)["aov"]
    assert gmv.status == "unavailable" and "not zero" in gmv.reason and gmv.answer is None
    assert aov.status == "unavailable" and "query failed (E_DB_TIMEOUT)" in aov.reason
    revenue = next(x for x in s.sections if x.spec.id == "revenue")
    assert revenue.status == "partial" and s.status == "partial"
    assert any("Revenue performance: Gross Merchandise Value (GMV) unavailable" in x
               for x in s.limitations)  # fmt: skip
    assert "Gross Merchandise Value (GMV): no data" in s.to_markdown()
    # other sections are unaffected
    assert next(x for x in s.sections if x.spec.id == "funnel").status == "complete"


def test_a_null_value_is_not_measurable_and_a_zero_baseline_has_no_relative_change() -> None:
    runner = Scripted(rows={
        ("customer_nmv_12m.total", "2025-01-01"): total(None) if False else
        [{"numerator": None, "denominator": None, "value": None}],
        ("order_count.total", "2024-01-01"): total(0),
    })  # fmt: skip
    s = build(runner)
    cv, oc = lines(s)["customer_nmv_12m"], lines(s)["order_count"]
    assert cv.status == "not_measurable" and "NULL, not zero" in cv.reason
    assert oc.status == "compared" and oc.change_pct_id is None and oc.material is None


def test_provisional_values_follow_the_monthly_maturity_flag() -> None:
    immature = [{"month_start": date(2025, 12, 1), "numerator": D(1), "denominator": None,
                 "value": D(1), "is_refund_mature": False}]  # fmt: skip
    s = build(Scripted(rows={("nmv.monthly", "2025-01-01"): immature}))
    assert lines(s)["nmv"].provisional is True
    assert lines(s)["order_count"].provisional is False  # no refund-maturity concept
    assert any("Provisional values" in x for x in s.limitations)
    assert lines(build())["nmv"].provisional is False  # FakeRunner rows are mature


# ---------------------------------------------------------------------------- executive summary
def test_material_changes_lead_the_executive_summary_with_breadth() -> None:
    rows = {}
    for kpi, cur, prev in (
        ("gmv", 1500, 1000),
        ("nmv", 1300, 1000),
        ("net_revenue", 1250, 1000),
        ("order_count", 900, 1000),
    ):
        rows[(f"{kpi}.total", "2025-01-01")] = total(cur)
        rows[(f"{kpi}.total", "2024-01-01")] = total(prev)
    s = build(Scripted(rows=rows), insights=False)
    texts = [t for _, t in s.executive]
    assert lines(s)["gmv"].material and lines(s)["order_count"].material
    assert texts[0].startswith("Gross Merchandise Value (GMV) increased")  # largest change first
    assert sum(sid == "revenue" for sid, _ in s.executive) == EXECUTIVE_PER_SECTION
    assert any(t.startswith("Orders Placed decreased") for t in texts)
    every = {x.answer.direct_answer for x in lines(s).values() if x.answer}
    assert set(texts) <= every  # verified answer text only


# ---------------------------------------------------------------------------- insights
def scripted() -> Any:
    from tests.unit.intel.test_insight_engine import scripted_runner  # noqa: PLC0415

    return scripted_runner()


def test_insights_appear_once_in_their_own_section_with_diagnoses() -> None:
    s = build(scripted())
    assert s.insight_report is not None
    placed = [(sec.spec.id, i.rule_id, i.id) for sec in s.sections for i in sec.insights]
    assert len({i for *_, i in placed}) == len(placed) == len(s.insight_report.insights)
    owner = {r: spec.id for spec in SECTIONS for r in spec.rules}
    assert all(owner[rule] == sid for sid, rule, _ in placed)
    delivery = next(x for x in s.sections if x.spec.id == "delivery")
    i04 = next(i for i in delivery.insights if i.rule_id == "I04")
    assert i04.diagnosis is not None and i04.diagnosis.verification.ok
    for _, text in s.executive:
        assert not CAUSAL.search(text)
    plain = build(scripted(), diagnose=False)
    assert all(i.diagnosis is None for sec in plain.sections for i in sec.insights)
    off = build(scripted(), insights=False)
    assert off.insight_report is None and not any(sec.insights for sec in off.sections)


def test_an_insight_failure_leaves_the_kpi_values_standing(monkeypatch: pytest.MonkeyPatch) -> None:
    from mgip.agent.intel import summary as mod  # noqa: PLC0415

    def boom(*_: Any, **__: Any) -> Any:
        raise ValueError("boom")

    monkeypatch.setattr(mod.InsightEngine, "run", boom)
    s = build(scripted())
    assert s.insights_error == "ValueError" and s.insight_report is None
    assert all(x.status == "compared" for x in lines(s).values())
    assert any("Insights could not be evaluated" in x for x in s.limitations)


# ---------------------------------------------------------------------------- follow-ups
def test_follow_ups_are_valid_unique_and_never_repeat_the_summary() -> None:
    s = build(scripted())
    shown = {plan_id(x.plan) for x in lines(s).values() if x.plan}
    shown |= {p for sec in s.sections for b in sec.breakdowns for p in b.plan_ids}
    seen: set[str] = set()
    for sec in s.sections:
        assert len(sec.follow_ups) <= FOLLOW_UPS_PER_SECTION
        for f in sec.follow_ups:
            r = resolve(f.proposal, layer())
            assert isinstance(r, Plan) and plan_id(r) == f.plan_id
            assert f.plan_id not in shown and f.plan_id not in seen, f.question
            seen.add(f.plan_id)
            if f.source_kind == "insight":  # an insight's follow-up stays in its section
                assert f.source_id in {i.id for i in sec.insights}
    assert seen  # suggestions exist
    assert all(not sec.follow_ups for sec in build(scripted(), follow_ups=False).sections)


# ---------------------------------------------------------------------------- output contract
def test_the_summary_is_deterministic_and_discloses_synthetic_data() -> None:
    a, b = build(scripted()), build(scripted())
    assert a.to_markdown() == b.to_markdown()
    assert [(f.id, f.plan_id) for sec in a.sections for f in sec.follow_ups] == [
        (f.id, f.plan_id) for sec in b.sections for f in sec.follow_ups
    ]
    md = a.to_markdown()
    assert md.count(layer().catalog.synthetic_data_disclaimer) == 2
    assert "not a statistical significance test" in md and "{{" not in md


def test_evidence_references_are_preserved() -> None:
    s = build(scripted())
    for x in lines(s).values():
        ids = [i for i in (x.current_id, x.previous_id, x.change_id, x.change_pct_id) if i]
        assert ids and all(i in x.bundle.items for i in ids), x.kpi
        cited = set(x.answer.verification.evidence_used)
        assert cited <= set(x.bundle.items)
    for sec in s.sections:
        for b in sec.breakdowns:
            if b.answer is not None:
                assert set(b.answer.verification.evidence_used) <= set(b.bundle.items)


def test_seller_concentration_is_unavailable_with_too_few_sellers_and_compared_otherwise() -> None:
    s = build()  # FakeRunner returns three sellers
    conc = next(x for x in s.sections if x.spec.id == "sellers").breakdowns[0]
    assert conc.status == "unavailable" and "fewer sellers" in conc.reason
    sellers = lambda base: [{"seller_id": i, "seller_name": f"S{i}", "sellers_in_scope": 12,  # noqa: E731
                             "numerator": D(base - i), "denominator": None, "value": D(base - i)}
                            for i in range(1, 13)]  # fmt: skip
    rows = {("gmv.by_seller", "2025-01-01"): sellers(100), ("gmv.by_seller", "2024-01-01"): sellers(50),
            ("gmv.total", "2025-01-01"): total(sum(100 - i for i in range(1, 13)) + 500),
            ("gmv.total", "2024-01-01"): total(sum(50 - i for i in range(1, 13)) + 100)}  # fmt: skip
    s2 = build(Scripted(rows=rows), insights=False)
    conc = next(x for x in s2.sections if x.spec.id == "sellers").breakdowns[0]
    assert conc.status == "ok" and conc.answer is not None and conc.answer.verification.ok
    ((_, cur, prev),) = conc.values
    assert cur is not None and prev is not None
    want = D(sum(100 - i for i in range(1, 11))) / D(sum(100 - i for i in range(1, 13)) + 500)
    assert abs(conc.bundle.items[cur].value - want) < D(
        "1e-25"
    )  # the test side uses the default 28-digit context


def test_the_summary_module_imports_no_database_sql_provider_or_ui_code() -> None:
    forbidden = ("sqlalchemy", "psycopg", "anthropic", "google", "streamlit", "httpx", "mgip.db",
                 "mgip.agent.sql", "mgip.agent.llm.anthropic", "mgip.agent.llm.gemini",
                 "mgip.app")  # fmt: skip
    tree = ast.parse((INTEL_DIR / "summary.py").read_text(encoding="utf-8"))
    names = [a.name for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names]
    names += [n.module or "" for n in ast.walk(tree) if isinstance(n, ast.ImportFrom)]
    assert not [n for n in names if n.startswith(forbidden)]
