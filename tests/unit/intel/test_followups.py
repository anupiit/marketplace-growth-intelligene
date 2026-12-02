"""Phase 9D follow-up questions: deterministic, validated through the approved resolver, never run
until chosen. No database, no LLM, no API key."""

from __future__ import annotations

import ast
import re
from dataclasses import replace
from datetime import date
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from mgip.agent.graph.intent import Plan, resolve
from mgip.agent.intel.engine import InsightEngine
from mgip.agent.intel.followups import (
    CATEGORY_ORDER,
    FollowUpConfig,
    FollowUpContext,
    FollowUpGenerator,
    FollowUpSet,
    diagnosis_id,
    period_label,
    plan_id,
    render_question,
)
from mgip.agent.intel.model import Investigation
from mgip.agent.llm.schemas import IntentProposal
from mgip.agent.verify import CAUSAL
from mgip.eval.config import load_config
from mgip.eval.dataset import load_dataset
from tests.unit.agent.analysis_fixtures import layer
from tests.unit.app.fakes import WINDOW, FakeRunner
from tests.unit.intel.fixtures import PAIR

W = (date(2023, 1, 1), date(2026, 1, 1))  # data end exclusive, as the dataset window
Y25 = {"start": "2025-01-01", "end": "2025-12-31"}
Y24 = {"start": "2024-01-01", "end": "2024-12-31"}
Q3 = {"start": "2025-07-01", "end": "2025-09-30"}
Q3P = {"start": "2024-07-01", "end": "2024-09-30"}
INTEL_DIR = Path(__file__).resolve().parents[3] / "src" / "mgip" / "agent" / "intel"


def gen(**kw: Any) -> FollowUpGenerator:
    return FollowUpGenerator(layer(), FollowUpConfig(**kw))


def ctx(window: Any = W, question: str = "q", bundle: Any = None, **proposal: Any) -> Any:
    p = IntentProposal(**proposal)
    plan = resolve(p, layer())
    assert isinstance(plan, Plan), plan
    return FollowUpContext(question, p, plan, window, bundle)


def check_executable(fs: FollowUpSet, c: FollowUpContext, limit: int = 3) -> None:
    """Every shown suggestion resolves to exactly the plan it references, and is never the
    current plan, a repeat, causal or numeric beyond period labels and filters."""
    assert len(fs.suggestions) <= limit
    assert len({s.plan_id for s in fs.suggestions}) == len(fs.suggestions)
    assert len({s.id for s in fs.suggestions}) == len(fs.suggestions)
    for s in fs.suggestions:
        r = resolve(s.proposal, layer())
        assert isinstance(r, Plan), (s.question, r)
        assert plan_id(r) == s.plan_id and s.plan_id != plan_id(c.plan)
        assert tuple(dict.fromkeys(x.template_id for x in r.calls)) == s.template_ids
        assert set(s.template_ids) <= set(layer().templates)
        assert render_question(r, s.proposal, layer(), "default") == s.question or (
            s.source_kind == "diagnosis"
        )
        assert not CAUSAL.search(s.question) and not CAUSAL.search(s.rationale)
        stripped = s.question
        for k in layer().kpi_ids:  # catalog names may contain digits ("90-Day ...")
            stripped = stripped.replace(layer().definition(k).name, "")
        for label in (s.period, s.comparison_period or ""):
            stripped = stripped.replace(label, "")
        if s.proposal.seller_id is not None:
            stripped = stripped.replace(str(s.proposal.seller_id), "")
        if s.proposal.months_since_first_order is not None:
            stripped = stripped.replace(f"month {s.proposal.months_since_first_order}", "")
        assert not re.search(r"\d", stripped), s.question
    order = [CATEGORY_ORDER.index(s.category) for s in fs.suggestions]
    assert order == sorted(order)


# ---------------------------------------------------------------------------- relevance
def test_a_kpi_value_gets_segment_period_and_related_suggestions() -> None:
    c = ctx(intent="kpi_value", kpi="gmv", period=Y25)
    fs = gen().generate(c)
    check_executable(fs, c)
    assert [(s.category, s.proposal.intent, s.proposal.kpi) for s in fs.suggestions] == [
        ("segment", "contribution", "gmv"),
        ("period", "compare_periods", "gmv"),
        ("related_kpi", "kpi_value", "nmv"),
    ]
    q = [s.question for s in fs.suggestions]
    assert q[0] == ("What share of Gross Merchandise Value (GMV) in 2025 came from each product "
                    "category?")  # fmt: skip
    assert q[1] == "How did Gross Merchandise Value (GMV) in 2025 compare with 2024?"
    assert all(s.source_kind == "answer" and s.source_id is None for s in fs.suggestions)
    assert fs.suggestions[0].dimension == "product category" and fs.suggestions[1].period == "2025"
    assert fs.suggestions[1].comparison_period == "2024"


def test_a_compare_gets_a_breakdown_of_the_same_change_and_a_trend_across_both_periods() -> None:
    c = ctx(intent="compare_periods", kpi="gmv", period=Y25, comparison_period=Y24)
    fs = gen().generate(c)
    check_executable(fs, c)
    seg, per, rel = fs.suggestions
    assert seg.proposal.intent == "explain_change" and seg.proposal.breakdown == "top_category"
    assert seg.question == ("Which product categories accounted for the change in Gross "
                            "Merchandise Value (GMV) between 2024 and 2025?")  # fmt: skip
    assert per.proposal.intent == "trend" and per.question.endswith("from 2024 to 2025?")
    assert rel.proposal.kpi == "nmv" and rel.proposal.intent == "compare_periods"


def test_an_explained_rate_change_offers_another_dimension_never_a_seller_decomposition() -> None:
    c = ctx(intent="explain_change", kpi="return_rate", breakdown="top_category", period=Y25,
            comparison_period=Y24)  # fmt: skip
    fs = gen().generate(c)
    check_executable(fs, c)
    assert not any(s.proposal.intent == "explain_change" and s.proposal.breakdown == "seller"
                   for s in fs.suggestions)  # fmt: skip


def test_a_rate_ranking_suggests_the_least_favourable_first() -> None:
    c = ctx(intent="kpi_value", kpi="on_time_delivery_rate", period=Y25)
    fs = gen().generate(c)
    check_executable(fs, c)
    seg = fs.suggestions[0]
    assert seg.proposal.intent == "ranking" and seg.proposal.order == "bottom"  # higher is better
    assert "lowest" in seg.question
    c2 = ctx(intent="kpi_value", kpi="return_rate", period=Y25)
    seg2 = gen().generate(c2).suggestions[0]
    assert seg2.proposal.order == "top" and "highest" in seg2.question  # lower is better


def test_a_definition_answer_gets_the_kpi_over_the_last_full_year() -> None:
    c = ctx(intent="kpi_definition", kpi="aov")
    fs = gen().generate(c)
    check_executable(fs, c)
    assert [s.question for s in fs.suggestions] == [
        "What was the monthly trend of Average Order Value (AOV) in 2025?",
        "What was Average Order Value (AOV) in 2025?",
    ]


# ---------------------------------------------------------------------------- validation
def test_unsupported_ambiguous_and_undecomposable_candidates_are_rejected_with_reasons() -> None:
    bad = {
        "refused": IntentProposal(intent="explain_change", kpi="aov", breakdown="top_category",
                                  period=Q3, comparison_period=Q3P),  # order grain by category
        "clarification": IntentProposal(intent="explain_change", kpi="revenue",
                                        period=Q3, comparison_period=Q3P),
        "not_decomposable": IntentProposal(intent="explain_change", kpi="return_rate",
                                           breakdown="seller", period=Q3, comparison_period=Q3P),
        "period_unavailable": IntentProposal(intent="kpi_value", kpi="gmv",
                                             period={"start": "2021-01-01", "end": "2021-12-31"}),
        "partial_months": IntentProposal(
            intent="explain_change", kpi="session_conversion_rate", breakdown="session_dimension",
            session_dimension="channel", period={"start": "2025-07-05", "end": "2025-09-30"},
            comparison_period={"start": "2024-07-05", "end": "2024-09-30"}),
    }  # fmt: skip
    report = stub_report([("in_bad", "Stub", list(bad.values()))])
    c = ctx(intent="kpi_value", kpi="gmv", period=Y25)
    fs = gen(max_resolutions=40).generate(c, report)  # type: ignore[arg-type]
    check_executable(fs, c)
    codes = {r.code: r for r in fs.rejected if r.source_id == "in_bad"}
    assert set(codes) == set(bad)
    assert "aov" in codes["refused"].reason or "category" in codes["refused"].reason
    assert "several KPIs" in codes["clarification"].reason
    assert not any(s.source_id == "in_bad" for s in fs.suggestions)


def test_duplicates_the_current_question_and_asked_plans_are_suppressed() -> None:
    c = ctx(intent="kpi_value", kpi="gmv", period=Y25)
    yoy = IntentProposal(intent="compare_periods", kpi="gmv", period=Y25, comparison_period=Y24)
    same = IntentProposal(intent="kpi_value", kpi="gmv", period=Y25)  # the answered question
    report = stub_report([("in_a", "First", [yoy, yoy, same])])
    fs = gen(max_suggestions=8, max_resolutions=40).generate(c, report)  # type: ignore[arg-type]
    check_executable(fs, c, limit=8)
    by = [(r.code, r.source_id) for r in fs.rejected]
    assert ("duplicate", "in_a") in by and ("duplicate_current", "in_a") in by
    insight = [s for s in fs.suggestions if s.category == "insight"]
    assert len(insight) == 1 and insight[0].proposal == yoy
    assert len(fs.suggestions) > 3
    # the period candidate with the same plan comes later and is a duplicate of the insight one
    assert ("duplicate", None) in by
    # asked in this session: suppressed everywhere
    again = gen(max_suggestions=8, max_resolutions=40).generate(
        c,
        report,
        asked=[insight[0].plan_id],  # type: ignore[arg-type]
    )
    assert insight[0].plan_id not in {s.plan_id for s in again.suggestions}
    assert any(r.code == "asked" for r in again.rejected)


def test_text_identical_to_the_question_is_a_duplicate() -> None:
    c = ctx(intent="kpi_value", kpi="gmv", period=Y25,
            question="How did Gross Merchandise Value (GMV) in 2025 compare with 2024?")  # fmt: skip
    fs = gen().generate(c)
    assert all("compare with 2024" not in s.question for s in fs.suggestions)
    assert any(r.code == "duplicate_current" for r in fs.rejected)


def test_causal_wording_is_rejected() -> None:
    p = IntentProposal(intent="compare_periods", kpi="nmv", period=Y25, comparison_period=Y24)
    report = stub_report([("in_c", "NMV fell because of returns", [p])])
    c = ctx(intent="kpi_value", kpi="gmv", period=Y25)
    fs = gen().generate(c, report)  # type: ignore[arg-type]
    assert [r.code for r in fs.rejected if r.source_id == "in_c"] == ["causal_wording"]
    assert not any(s.source_id == "in_c" for s in fs.suggestions)


def test_periods_outside_the_window_are_never_suggested() -> None:
    c = ctx(intent="kpi_value", kpi="gmv", period={"start": "2023-01-01", "end": "2023-12-31"})
    fs = gen().generate(c)
    check_executable(fs, c)
    assert not any(s.category == "period" for s in fs.suggestions)
    assert any(r.code == "period_unavailable" for r in fs.rejected)
    # without a window (unknown), periods are not checked; plans must still resolve
    assert any(s.category == "period" for s in gen().generate(replace(c, window=None)).suggestions)


# ---------------------------------------------------------------------------- context
def test_missing_period_context_yields_no_invented_period() -> None:
    c = ctx(intent="kpi_value", kpi="gmv")  # full history: no period to compare or break down
    fs = gen().generate(c)
    check_executable(fs, c)
    (only,) = fs.suggestions  # the same full history over time; no period is invented
    assert only.proposal.intent == "trend" and only.proposal.period is None
    assert only.question.endswith("across the full history?")
    # a definition without a known data window: nothing can be anchored, so nothing is suggested
    d = ctx(window=None, intent="kpi_definition", kpi="aov")
    empty = gen().generate(d)
    assert empty.suggestions == () and empty.candidates == 0 and empty.resolve_calls == 0
    assert empty.to_markdown() == "No follow-up question is available for this answer."


def test_snapshot_answers_compare_snapshots_and_show_the_preceding_year() -> None:
    c = ctx(intent="kpi_value", kpi="seller_defect_rate", snapshot_date="2025-12-01")
    fs = gen().generate(c)
    check_executable(fs, c)
    assert [s.question for s in fs.suggestions] == [
        "How did Seller Defect Rate at the 2025-12-01 snapshot compare with the 2024-12-01 "
        "snapshot?",
        "What was the monthly trend of Seller Defect Rate over the snapshots from 2025-01-01 to "
        "2025-12-01?",
    ]
    # a snapshot dated on the data end is inside the window (the snapshot exists)
    end = ctx(intent="kpi_value", kpi="seller_defect_rate", snapshot_date="2026-01-01")
    assert len(gen().generate(end).suggestions) == 2


def test_a_one_year_cohort_trend_is_compared_with_the_year_before_with_its_filter() -> None:
    c = ctx(intent="trend", kpi="cohort_retention_rate", period=Y24, months_since_first_order=1)
    fs = gen().generate(c)
    check_executable(fs, c)
    (s,) = fs.suggestions
    assert s.proposal.months_since_first_order == 1 and s.comparison_period == (
        "the 2023 acquisition cohorts"
    )


def test_missing_or_empty_insight_reports_change_nothing() -> None:
    c = ctx(intent="compare_periods", kpi="gmv", period=Y25, comparison_period=Y24)
    a = gen().generate(c)
    b = gen().generate(c, stub_report([]))  # type: ignore[arg-type]
    assert [s.id for s in a.suggestions] == [s.id for s in b.suggestions]


def answer_bundle(p: IntentProposal, runner: Any) -> Any:
    from mgip.app.services.backend import offline_gateway  # noqa: PLC0415
    from mgip.eval.runner import EvalAnalyst  # noqa: PLC0415

    a = EvalAnalyst(layer=layer(), gateway=offline_gateway(p), runner=runner,
                    dataset=lambda: WINDOW)  # fmt: skip
    assert a.ask("q").outcome == "answered"
    return a.last_bundle


def test_a_lead_category_is_read_from_the_verified_answer_evidence() -> None:
    from tests.unit.intel.test_diagnose import TableRunner, gmv_table  # noqa: PLC0415

    p = IntentProposal(intent="explain_change", kpi="gmv", breakdown="top_category", period=Y25,
                       comparison_period=Y24)  # fmt: skip
    table = gmv_table({"electronics": 500, "fashion": 300, "home_kitchen": 380},
                      {"electronics": 520, "fashion": 150, "home_kitchen": 400})  # fmt: skip
    bundle = answer_bundle(p, TableRunner(table))
    c = ctx(bundle=bundle, **p.model_dump(exclude_none=True))
    fs = gen().generate(c)
    check_executable(fs, c)
    drill = fs.suggestions[0]  # fashion moved most (+150), whatever the sign of the others
    assert drill.proposal.breakdown == "seller" and drill.proposal.top_category == "fashion"
    assert drill.question == ("Which sellers had the highest Gross Merchandise Value (GMV) in the "
                              "fashion category in 2025?")  # fmt: skip
    assert "largest measured movement" in drill.rationale
    # no movement at all: no lead category is claimed
    flat = answer_bundle(p, FakeRunner())  # identical rows in both periods
    still = gen().generate(ctx(bundle=flat, **p.model_dump(exclude_none=True)))
    assert not any(s.proposal.top_category for s in still.suggestions)


# ---------------------------------------------------------------------------- insights, diagnoses
def test_insight_driven_suggestions_come_first_and_name_their_insight() -> None:
    from tests.unit.intel.test_insight_engine import scripted_runner  # noqa: PLC0415

    report = InsightEngine(layer()).run(PAIR, scripted_runner(), ("I05",))
    (ins,) = report.insights
    c = ctx(intent="explain_change", kpi="return_rate", breakdown="top_category", period=Y25,
            comparison_period=Y24)  # fmt: skip
    fs = gen().generate(c, report)
    check_executable(fs, c)
    first = fs.suggestions[0]
    assert first.category == "insight" and first.source_kind == "insight"
    assert first.source_id == ins.id and ins.title in first.rationale
    assert first.proposal in [i.proposal for i in ins.investigations]
    # return rate has no other decomposable dimension (seller is a partial ranking of a rate)
    assert not any(s.category == "segment" for s in fs.suggestions)


def test_diagnosis_driven_suggestions_follow_the_measured_dimension_ranking() -> None:
    from tests.unit.intel.test_insight_engine import scripted_runner  # noqa: PLC0415

    report = InsightEngine(layer()).run(PAIR, scripted_runner(), ("I04",), diagnose=True)
    (ins,) = report.insights
    d = ins.diagnosis
    assert d is not None and d.decomposed
    c = ctx(intent="compare_periods", kpi="on_time_delivery_rate", period=Y25,
            comparison_period=Y24)  # fmt: skip
    fs = gen(max_suggestions=3).generate(c, None, [d])
    check_executable(fs, c)
    first = fs.suggestions[0]
    assert first.source_kind == "diagnosis" and first.source_id == diagnosis_id(d)
    top = d.decomposed[0]
    assert first.proposal.intent == "explain_change" and first.proposal.breakdown == top.breakdown
    if top.offsetting:
        assert "moved against the overall change" in first.question
    else:
        assert "most concentrated movement" in first.rationale
    # the same diagnosis attached to its insight gives the same diagnosis suggestions
    via = gen().generate(c, report)
    assert first.plan_id in {s.plan_id for s in via.suggestions}


# ---------------------------------------------------------------------------- determinism
def test_ordering_and_ids_are_deterministic_and_stable() -> None:
    c = ctx(intent="kpi_value", kpi="gmv", period=Y25)
    a, b = gen().generate(c), gen().generate(c)
    assert [(s.id, s.question, s.plan_id) for s in a.suggestions] == [
        (s.id, s.question, s.plan_id) for s in b.suggestions
    ]
    # pinned: ids depend only on the plan, category and source (a change here is a contract change)
    assert [s.plan_id for s in a.suggestions] == ["pl_471ca068d822", "pl_b756c12fecba",
                                                  "pl_bf49b33f339b"]  # fmt: skip
    assert a.current_plan_id == plan_id(c.plan)
    # the same plan reached from another answer keeps its plan id
    other = gen().generate(ctx(intent="ranking", kpi="return_rate", breakdown="top_category",
                               period=Y25))  # fmt: skip
    assert "pl_bf49b33f339b" in {s.plan_id for s in other.suggestions}  # NMV in 2025


def test_selection_is_bounded_and_resolution_is_lazy() -> None:
    c = ctx(intent="compare_periods", kpi="session_conversion_rate", period=Y25,
            comparison_period=Y24)  # fmt: skip
    fs = gen().generate(c)
    check_executable(fs, c)
    assert fs.resolve_calls < fs.candidates  # stopped once the slots were filled
    tight = gen(max_resolutions=1).generate(c)
    assert tight.resolve_calls == 1 and len(tight.suggestions) <= 1
    assert len(gen(max_suggestions=2).generate(c).suggestions) == 2


def test_period_labels() -> None:
    d = date
    assert period_label(d(2025, 1, 1), d(2025, 12, 31)) == "2025"
    assert period_label(d(2025, 7, 1), d(2025, 9, 30)) == "2025-Q3"
    assert period_label(d(2025, 1, 1), d(2025, 6, 30)) == "H1 2025"
    assert period_label(d(2025, 3, 1), d(2025, 3, 31)) == "March 2025"
    assert period_label(d(2024, 1, 1), d(2025, 12, 31)) == "2024 to 2025"
    assert period_label(d(2025, 2, 1), d(2025, 4, 30)) == "February 2025 to April 2025"
    assert period_label(d(2025, 1, 5), d(2025, 2, 3)) == "2025-01-05 to 2025-02-03"


def test_a_quarter_also_gets_the_preceding_quarter() -> None:
    c = ctx(intent="kpi_value", kpi="gmv", period=Q3)
    fs = gen(max_suggestions=4).generate(c)
    qs = [s.question for s in fs.suggestions]
    assert "How did Gross Merchandise Value (GMV) in 2025-Q3 compare with 2024-Q3?" in qs
    allq = [s.question for s in gen(max_suggestions=6).generate(c).suggestions]
    assert "How did Gross Merchandise Value (GMV) in 2025-Q3 compare with 2025-Q2?" in allq


# ---------------------------------------------------------------------------- property: v1 gold
def test_every_v1_answered_case_gets_only_executable_suggestions() -> None:
    cfg = load_config()
    ds = load_dataset(cfg.path(cfg.dataset))
    stats = {"cases": 0, "with": 0, "suggestions": 0}
    for case in ds.cases:
        p = case.expected.proposal
        plan = resolve(p, layer())
        if not isinstance(plan, Plan):
            continue
        c = FollowUpContext(case.question, p, plan, W)
        fs = gen().generate(c)
        check_executable(fs, c)
        stats["cases"] += 1
        stats["with"] += bool(fs.suggestions)
        stats["suggestions"] += len(fs.suggestions)
    assert stats["cases"] >= 80
    assert stats["with"] >= stats["cases"] - 10, stats


# ---------------------------------------------------------------------------- isolation
FORBIDDEN = ("sqlalchemy", "psycopg", "anthropic", "google", "streamlit", "httpx", "mgip.db",
             "mgip.agent.sql", "mgip.agent.llm.anthropic", "mgip.agent.llm.gemini",
             "mgip.agent.llm.base", "mgip.app", "mgip.agent.semantic.service")  # fmt: skip


def test_the_generator_imports_no_database_sql_provider_or_ui_code() -> None:
    tree = ast.parse((INTEL_DIR / "followups.py").read_text(encoding="utf-8"))
    names = [a.name for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names]
    names += [n.module or "" for n in ast.walk(tree) if isinstance(n, ast.ImportFrom)]
    for name in names:
        assert not name.startswith(FORBIDDEN), name


# ---------------------------------------------------------------------------- helpers
def stub_report(items: list[tuple[str, str, list[IntentProposal]]]) -> Any:
    """An object with the InsightReport surface the generator reads (insights in order)."""
    return SimpleNamespace(insights=[
        SimpleNamespace(id=i, title=t, diagnosis=None,
                        investigations=tuple(Investigation("x", p) for p in ps))
        for i, t, ps in items
    ])  # fmt: skip


@pytest.fixture(autouse=True)
def _no_llm(monkeypatch: pytest.MonkeyPatch) -> None:
    """Offline by construction: any attempt to build a provider gateway fails the test."""

    def boom(*_: Any, **__: Any) -> Any:
        raise AssertionError("a language model was requested")

    monkeypatch.setattr("mgip.agent.llm.get_gateway", boom)
