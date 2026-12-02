"""Phase 9B integration boundary: the insight node is optional, off by default, and never changes the
answer, its evidence, its verification or the audit record of the Phase 7 analyst."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from mgip.agent.graph.workflow import Analyst
from mgip.agent.intel.engine import InsightEngine
from mgip.agent.llm.schemas import IntentProposal, PeriodProposal
from mgip.app.services.backend import offline_gateway
from mgip.config.settings import Settings
from mgip.eval.runner import CapturingAudit, EvalAnalyst, bundle_view
from tests.unit.agent.analysis_fixtures import layer
from tests.unit.app.fakes import WINDOW, FakeRunner

Y25 = PeriodProposal(start="2025-01-01", end="2025-12-31")
Y24 = PeriodProposal(start="2024-01-01", end="2024-12-31")
EXPLAIN = IntentProposal(intent="explain_change", kpi="on_time_delivery_rate", breakdown="carrier",
                         period=Y25, comparison_period=Y24)  # fmt: skip
VALUE = IntentProposal(intent="kpi_value", kpi="gmv", period=Y25)


def ask(proposal: IntentProposal, tmp: Path, insights: InsightEngine | None) -> tuple[Any, ...]:
    audit = CapturingAudit(tmp / "audit.jsonl")
    a = EvalAnalyst(layer=layer(), gateway=offline_gateway(proposal), runner=FakeRunner(),
                    dataset=lambda: WINDOW, audit=audit, insights=insights)  # fmt: skip
    resp = a.ask("question")
    return resp, a.last_bundle, audit.last, a


def test_the_switch_is_off_by_default() -> None:
    assert Settings.model_fields["analyst_insights"].default is False
    a = Analyst(layer=layer(), gateway=offline_gateway(VALUE), runner=FakeRunner(),
                dataset=lambda: WINDOW)  # fmt: skip
    assert a.insights is None and "insights" not in a._graph.nodes


def test_disabled_response_and_audit_have_no_insight_fields(tmp_path: Path) -> None:
    resp, _, record, _ = ask(EXPLAIN, tmp_path, None)
    assert resp.outcome == "answered" and resp.insights is None
    assert "insights" not in record


def test_enabled_insights_leave_the_answer_evidence_and_audit_unchanged(tmp_path: Path) -> None:
    off, off_bundle, off_rec, _ = ask(EXPLAIN, tmp_path / "off", None)
    on, on_bundle, on_rec, analyst = ask(EXPLAIN, tmp_path / "on", InsightEngine(layer()))
    assert "insights" in analyst._graph.nodes
    assert on.answer == off.answer  # direct answer, findings, evidence table, verification
    assert on.to_markdown() == off.to_markdown()
    assert bundle_view(on_bundle) == bundle_view(off_bundle)
    assert on.insights is not None and on.insights.bundle is not on_bundle
    assert set(on_bundle.items) == set(off_bundle.items)  # nothing appended to the answer
    volatile = {"request_id", "timings_ms", "insights"}
    assert {k: v for k, v in on_rec.items() if k not in volatile} == {
        k: v for k, v in off_rec.items() if k not in volatile
    }
    assert on_rec["insights"]["outcomes"][0]["rule"] == "I04"


def test_questions_without_a_matching_rule_get_no_report(tmp_path: Path) -> None:
    resp, _, record, _ = ask(VALUE, tmp_path, InsightEngine(layer()))
    assert resp.outcome == "answered" and resp.insights is None
    assert record["insights"] == {"rules_version": None, "outcomes": [], "error": None}


class Broken(InsightEngine):
    def from_answer(self, plan: Any, results: Any) -> Any:
        raise ValueError("boom")


def test_an_insight_failure_never_changes_the_answer(tmp_path: Path) -> None:
    off, *_ = ask(EXPLAIN, tmp_path / "off", None)
    on, _, record, _ = ask(EXPLAIN, tmp_path / "on", Broken(layer()))
    assert on.outcome == "answered" and on.answer == off.answer and on.insights is None
    assert record["insights"]["error"] == "ValueError"


def test_enabled_insights_add_no_queries_and_no_diagnosis_to_the_answer_path(
    tmp_path: Path,
) -> None:
    calls = {}
    for name, engine in (("off", None), ("on", InsightEngine(layer()))):
        runner = FakeRunner()
        a = EvalAnalyst(layer=layer(), gateway=offline_gateway(EXPLAIN), runner=runner,
                        dataset=lambda: WINDOW, audit=CapturingAudit(tmp_path / f"{name}.jsonl"),
                        insights=engine)  # fmt: skip
        resp = a.ask("question")
        calls[name] = list(runner.calls)
        if resp.insights is not None:
            assert all(i.diagnosis is None for i in resp.insights.insights)  # 9C is on demand
    assert calls["on"] == calls["off"]
