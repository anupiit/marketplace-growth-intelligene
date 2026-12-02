"""Phase 9B engine: planning through the approved resolver, execution boundary, determinism, evidence
references, wording rules and isolation (no database, SQL, provider SDK or UI in the package)."""

from __future__ import annotations

import ast
import re
from collections.abc import Callable
from datetime import date
from pathlib import Path
from typing import Any

import pytest

from mgip.agent.errors import AgentError, ErrorCode
from mgip.agent.graph.intent import Plan, resolve
from mgip.agent.intel.engine import InsightEngine
from mgip.agent.intel.model import InsightReport, PeriodPair
from mgip.agent.intel.rules import RULES, Ctx, NotFired, RuleSpec, explain
from mgip.agent.llm.schemas import IntentProposal
from mgip.agent.semantic.service import TemplateResult
from mgip.agent.verify import CAUSAL, NUMBER_WORDS, PLACEHOLDER
from tests.unit.agent.analysis_fixtures import layer
from tests.unit.app.fakes import FakeRunner
from tests.unit.intel import test_insight_rules as rules_t
from tests.unit.intel.fixtures import PAIR, engine, fresh

INTEL_DIR = Path(__file__).resolve().parents[3] / "src" / "mgip" / "agent" / "intel"


def positive_inputs() -> dict[str, dict[str, TemplateResult]]:
    """One firing input per rule (hand-computed in test_insight_rules)."""
    return {
        "I01": rules_t.i01((1100, 1000), (900, 1000)),
        "I02": rules_t.i02(rules_t.GOOD_CONV, ((710, 1000), (700, 1000))),
        "I03": rules_t.i03(rules_t.TOP_CUR, rules_t.TOP_PREV),
        "I04": rules_t.carriers({"carrier_a": (870, 1000), "carrier_b": (900, 1000)},
                          {"carrier_a": (900, 1000), "carrier_b": (900, 1000)}),
        "I05": rules_t.carriers({"fashion": (130, 1000)}, {"fashion": (100, 1000)},
                          template="return_rate"),
        "I06": rules_t.reasons({"x": 300, "y": 200}, {"x": 150, "y": 200}),
        "I07": rules_t.take({"a": (20, 200), "b": (160, 800)}, {"a": (80, 800), "b": (40, 200)}),
    }  # fmt: skip


def all_fired() -> list[tuple[Any, Any]]:
    out = []
    for rule, inputs in positive_inputs().items():
        b = fresh()
        o = engine().detect(rule, PAIR, inputs, b)
        assert o.status == "fired", (rule, o.reason)
        out.append((o.insight, b))
    return out


# ---------------------------------------------------------------------------- planning
@pytest.mark.parametrize("rule", sorted(RULES))
def test_every_rule_plans_only_approved_templates_through_the_resolver(rule: str) -> None:
    e = engine()
    plan = e.plan(rule, PAIR)
    assert plan.unavailable is None and plan.calls
    for key, call in plan.calls:
        assert call.template_id in layer().templates, key
    # the plan IS the resolver's plan for the rule's proposals (no second planning path)
    expected = []
    for alias, proposal in RULES[rule].requests(PAIR, e.config):
        r = resolve(proposal, layer())
        assert isinstance(r, Plan)
        expected += [(f"{alias}.{c.role}", c) for c in r.calls]
    assert list(plan.calls) == expected


def _custom(proposals: list[tuple[str, IntentProposal]]) -> RuleSpec:
    def detect(ctx: Ctx) -> NotFired:  # pragma: no cover - must never run
        raise AssertionError("an unavailable rule was detected")

    return RuleSpec("I01", "custom", lambda _p, _c: proposals, detect)


@pytest.mark.parametrize(
    "proposal",
    [
        explain("aov", "top_category", PAIR),  # order-grain KPI by category (catalog refusal)
        explain("session_conversion_rate", "seller", PAIR),  # sessions not attributable
        IntentProposal(intent="explain_change", kpi="nps", breakdown="carrier"),  # unknown KPI
    ],
)
def test_a_rule_needing_an_unsupported_breakdown_is_unavailable_and_runs_nothing(
    proposal: IntentProposal,
) -> None:
    e = InsightEngine(layer(), engine().config, {"I01": _custom([("x", proposal)])})
    runner = FakeRunner()
    report = e.run(PAIR, runner)
    (o,) = report.outcomes
    assert o.status == "unavailable" and o.reason.startswith("x: ")
    assert runner.calls == []


def test_identical_calls_run_once_and_failures_are_not_findings() -> None:
    runner = FakeRunner()
    engine().run(PAIR, runner)
    keys = [(t, tuple(sorted((k, repr(v)) for k, v in p.items()))) for t, p in runner.calls]
    assert len(keys) == len(set(keys))
    broken = FakeRunner(fail=AgentError(ErrorCode.E_DB_TIMEOUT, "boom"))
    report = engine().run(PAIR, broken)
    assert {o.status for o in report.outcomes} == {"not_assessed"}
    assert all("query failed" in o.reason for o in report.outcomes)
    assert report.insights == []


# ---------------------------------------------------------------------------- output contract
def scripted_runner() -> Callable[[str, dict[str, Any]], TemplateResult]:
    """Answers each planned call with the positive fixtures (by template and period)."""
    table: dict[tuple[str, str], TemplateResult] = {}
    for inputs in positive_inputs().values():
        for res in inputs.values():
            p = res.metadata["parameters"]
            start = p.get("period_start") or p.get("month_from")
            table[(res.metadata["template_id"], str(start))] = res
    fallback = FakeRunner()

    def run(template_id: str, params: dict[str, Any]) -> TemplateResult:
        start = params.get("period_start") or params.get("month_from")
        return table.get((template_id, str(start))) or fallback(template_id, params)

    return run


def test_run_is_deterministic_and_insights_are_unique_and_ordered() -> None:
    a = engine().run(PAIR, scripted_runner())
    b = engine().run(PAIR, scripted_runner())
    assert [o.status for o in a.outcomes] == [o.status for o in b.outcomes]
    assert [i.id for i in a.insights] == [i.id for i in b.insights]
    assert a.to_markdown() == b.to_markdown()
    ids = [i.id for i in a.insights]
    assert len(ids) == len(set(ids)) and len(ids) >= 5
    order = {r: n for n, r in enumerate(engine().config.priority)}
    assert [order[i.rule_id] for i in a.insights] == sorted(order[i.rule_id] for i in a.insights)


def test_insight_ids_depend_on_rule_version_period_and_segments_only() -> None:
    (i1, _), (i2, _) = all_fired()[3], all_fired()[3]  # I04 twice
    assert i1.id == i2.id and i1.id.startswith("in_")
    other = PeriodPair.year_on_year(date(2024, 1, 1), date(2024, 12, 31))
    o = engine().detect("I04", other, positive_inputs()["I04"], fresh())
    assert o.insight is not None and o.insight.id != i1.id


def test_every_cited_evidence_item_exists_and_is_traceable_to_approved_templates() -> None:
    for ins, b in all_fired():
        assert ins.evidence_ids and set(ins.evidence_ids) <= set(b.items)
        assert set(ins.value_evidence) <= set(b.items)
        cited = {m.group(1) for s in ins.statements for m in PLACEHOLDER.finditer(s.text)}
        assert cited == set(ins.evidence_ids)
        for i in ins.evidence_ids:
            assert set(b.items[i].template_ids) <= set(layer().templates), (ins.rule_id, i)
        assert ins.verification.ok and set(ins.verification.evidence_used) == cited
        assert "synthetic_data" in ins.caveat_ids


def test_statements_are_classified_and_only_facts_carry_numbers() -> None:
    digits = re.compile(r"\d")
    banned = re.compile(r"significan|statistic|p-value|confidence", re.I)
    for ins, _ in all_fired():
        kinds = {s.kind for s in ins.statements}
        assert {"observed", "hypothesis", "recommendation"} <= kinds, ins.rule_id
        for s in ins.statements:
            assert not banned.search(s.text)
            if s.kind in ("hypothesis", "recommendation"):
                assert not PLACEHOLDER.search(s.text) and not digits.search(s.text), s.text
                assert not NUMBER_WORDS.search(s.text) and not CAUSAL.search(s.text), s.text
            else:
                assert PLACEHOLDER.search(s.text) and not digits.search(
                    PLACEHOLDER.sub("", s.text)
                ), s.text
        for text in (ins.title, *ins.limitations, *(x.text for x in ins.investigations)):
            assert not digits.search(text) and not banned.search(text), text


def test_suggested_investigations_are_executable_approved_plans() -> None:
    for ins, _ in all_fired():
        assert ins.investigations, ins.rule_id
        for inv in ins.investigations:
            assert isinstance(resolve(inv.proposal, layer()), Plan), (ins.rule_id, inv.text)


def test_report_markdown_discloses_synthetic_data_and_is_not_significance_language() -> None:
    report = engine().run(PAIR, scripted_runner())
    md = report.to_markdown()
    assert report.bundle.disclaimer in md
    assert "not a statistical significance test" in md
    assert "{{" not in md and "Possible explanations (not established" in md
    empty = InsightReport(PAIR, 1, fresh())
    assert (
        "No insight met" in empty.to_markdown() and empty.bundle.disclaimer in empty.to_markdown()
    )


def test_the_engine_bundle_is_separate_from_any_answer_bundle() -> None:
    answer_bundle = fresh()
    before = dict(answer_bundle.items)
    report = engine().run(PAIR, scripted_runner())
    assert answer_bundle.items == before and report.bundle is not answer_bundle


# ---------------------------------------------------------------------------- answer-attached
def test_from_answer_judges_already_fetched_results_without_queries() -> None:
    proposal = explain("on_time_delivery_rate", "carrier", PAIR)
    plan = resolve(proposal, layer())
    assert isinstance(plan, Plan)
    inputs = positive_inputs()["I04"]
    results = {"main": inputs["carrier.main"], "previous": inputs["carrier.previous"]}
    report = engine().from_answer(plan, results)
    assert report is not None and [o.status for o in report.outcomes] == ["fired"]
    value = resolve(IntentProposal(intent="kpi_value", kpi="gmv"), layer())
    assert isinstance(value, Plan) and engine().from_answer(value, {}) is None


# ---------------------------------------------------------------------------- isolation
FORBIDDEN = ("sqlalchemy", "psycopg", "anthropic", "google", "streamlit", "httpx",
             "mgip.db", "mgip.agent.sql", "mgip.agent.llm.anthropic", "mgip.agent.llm.gemini",
             "mgip.agent.llm.base", "mgip.app")  # fmt: skip


@pytest.mark.parametrize("module", ["__init__", "config", "model", "rules", "engine"])
def test_engine_modules_import_no_database_sql_provider_or_ui_code(module: str) -> None:
    tree = ast.parse((INTEL_DIR / f"{module}.py").read_text(encoding="utf-8"))
    names = [a.name for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names]
    names += [n.module or "" for n in ast.walk(tree) if isinstance(n, ast.ImportFrom)]
    for name in names:
        assert not name.startswith(FORBIDDEN), (module, name)
