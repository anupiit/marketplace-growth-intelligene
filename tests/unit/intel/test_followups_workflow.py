"""Phase 9D integration boundary: follow-ups are optional, off by default, never change the answer,
its evidence, its verification or its queries, and a chosen follow-up runs through the unchanged
guided pipeline (Backend.ask_guided). No database, no LLM."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from streamlit.testing.v1 import AppTest

from mgip.agent.graph.workflow import Analyst
from mgip.agent.intel.engine import InsightEngine
from mgip.agent.intel.followups import FollowUpGenerator
from mgip.agent.llm.schemas import IntentProposal, PeriodProposal
from mgip.app.services.backend import AnalystBackend, offline_gateway
from mgip.app.state import LAST_RESPONSE
from mgip.eval.runner import CapturingAudit, EvalAnalyst, bundle_view
from tests.unit.agent.analysis_fixtures import layer
from tests.unit.app.fakes import WINDOW, FakeRunner

Y25 = PeriodProposal(start="2025-01-01", end="2025-12-31")
Y24 = PeriodProposal(start="2024-01-01", end="2024-12-31")
VALUE = IntentProposal(intent="kpi_value", kpi="gmv", period=Y25)
EXPLAIN = IntentProposal(intent="explain_change", kpi="on_time_delivery_rate", breakdown="carrier",
                         period=Y25, comparison_period=Y24)  # fmt: skip
DEFINITION = IntentProposal(intent="kpi_definition", kpi="aov")


def ask(p: IntentProposal, tmp: Path, followups: Any = None, insights: Any = None) -> Any:
    audit = CapturingAudit(tmp / "audit.jsonl")
    runner = FakeRunner()
    a = EvalAnalyst(layer=layer(), gateway=offline_gateway(p), runner=runner,
                    dataset=lambda: WINDOW, audit=audit, insights=insights,
                    followups=followups)  # fmt: skip
    resp = a.ask("question")
    return resp, a.last_bundle, audit.last, a, runner


def test_the_generator_is_off_by_default_and_the_graph_is_unchanged(tmp_path: Path) -> None:
    a = Analyst(layer=layer(), gateway=offline_gateway(VALUE), runner=FakeRunner(),
                dataset=lambda: WINDOW)  # fmt: skip
    assert a.followups is None and "insights" not in a._graph.nodes
    for p in (VALUE, DEFINITION):
        resp, _, record, *_ = ask(p, tmp_path / p.intent)
        assert resp.outcome == "answered" and resp.follow_ups is None
        assert "follow_ups" not in record and "origin" not in record and "insights" not in record


def test_runtime_and_backend_use_the_existing_switch() -> None:
    src = (Path(__file__).resolve().parents[3] / "src" / "mgip" / "agent" / "graph"
           / "runtime.py").read_text(encoding="utf-8")  # fmt: skip
    assert "followups=FollowUpGenerator(layer) if enabled else None" in src
    assert "enabled = get_settings().analyst_insights" in src


def test_enabled_follow_ups_leave_answer_evidence_queries_and_audit_unchanged(
    tmp_path: Path,
) -> None:
    for p in (VALUE, EXPLAIN, DEFINITION):
        off, off_b, off_rec, _, off_run = ask(p, tmp_path / f"off-{p.intent}")
        on, on_b, on_rec, _, on_run = ask(p, tmp_path / f"on-{p.intent}",
                                          FollowUpGenerator(layer()))  # fmt: skip
        assert on.answer == off.answer and on.to_markdown() == off.to_markdown()
        assert bundle_view(on_b) == bundle_view(off_b)
        assert on_run.calls == off_run.calls  # no suggested query is executed
        volatile = {"request_id", "timings_ms", "follow_ups"}
        assert {k: v for k, v in on_rec.items() if k not in volatile} == {
            k: v for k, v in off_rec.items() if k not in volatile
        }
        assert on.follow_ups is not None and on.follow_ups.suggestions, p.intent
        logged = on_rec["follow_ups"]
        assert [s["id"] for s in logged["suggestions"]] == [s.id for s in on.follow_ups.suggestions]
        assert logged["error"] is None and logged["resolve_calls"] >= 1
        assert "question" not in json.dumps(logged)  # ids and categories only, never text


def test_a_generator_failure_never_changes_the_answer(tmp_path: Path) -> None:
    class Broken(FollowUpGenerator):
        def generate(self, *a: Any, **k: Any) -> Any:
            raise ValueError("boom")

    off, *_ = ask(EXPLAIN, tmp_path / "off")
    on, _, record, *_ = ask(EXPLAIN, tmp_path / "on", Broken(layer()))
    assert on.outcome == "answered" and on.answer == off.answer and on.follow_ups is None
    assert record["follow_ups"]["error"] == "ValueError"


def test_insights_and_follow_ups_together_keep_their_own_outputs(tmp_path: Path) -> None:
    resp, _, record, *_ = ask(EXPLAIN, tmp_path, FollowUpGenerator(layer()),
                              InsightEngine(layer()))  # fmt: skip
    assert record["insights"]["outcomes"][0]["rule"] == "I04"
    assert resp.follow_ups is not None
    ids = {o.insight.id for o in resp.insights.outcomes if o.insight} if resp.insights else set()
    for s in resp.follow_ups.suggestions:
        assert s.source_kind == "answer" or s.source_id in ids


def test_unanswered_questions_get_no_follow_ups(tmp_path: Path) -> None:
    bad = IntentProposal(intent="explain_change", kpi="aov", breakdown="top_category", period=Y25,
                         comparison_period=Y24)  # fmt: skip
    resp, _, record, *_ = ask(bad, tmp_path, FollowUpGenerator(layer()))
    assert resp.outcome == "refused" and resp.follow_ups is None
    assert record["follow_ups"]["suggestions"] == []


# ---------------------------------------------------------------------------- guided execution
def backend(tmp: Path) -> tuple[AnalystBackend, CapturingAudit, FakeRunner]:
    audit = CapturingAudit(tmp / "audit.jsonl")
    runner = FakeRunner()
    base = Analyst(layer=layer(), gateway=offline_gateway(VALUE), runner=runner,
                   dataset=lambda: WINDOW, audit=audit,
                   followups=FollowUpGenerator(layer()))  # fmt: skip
    return AnalystBackend(base, live_gateway_factory=lambda: None), audit, runner


def test_a_chosen_follow_up_runs_exactly_its_validated_plan_through_ask_guided(
    tmp_path: Path,
) -> None:
    be, audit, runner = backend(tmp_path)
    first = be.ask_guided(VALUE)
    assert first.follow_ups is not None and first.follow_ups.suggestions
    assert audit.last is not None and "origin" not in audit.last
    for s in first.follow_ups.suggestions:
        runner.calls.clear()
        nxt = be.ask_guided(s.proposal, origin=f"follow_up:{s.id}")
        assert nxt.outcome == "answered" and nxt.answer is not None
        assert nxt.answer.verification.ok
        assert nxt.follow_ups is not None and nxt.follow_ups.current_plan_id == s.plan_id
        assert tuple(dict.fromkeys(t for t, _ in runner.calls)) == s.template_ids
        assert audit.last["origin"] == f"follow_up:{s.id}"
        # offline: the proposal comes from the fake gateway; no provider is ever called
        assert {c["provider"] for c in audit.last["llm"]} == {"fake"}


SCRIPT = """
import streamlit as st
from tests.unit.app.fakes import fake_backend
from mgip.app.screens import analyst
if "backend" not in st.session_state:
    st.session_state["backend"] = fake_backend(followups={followups})
analyst.render(st.session_state["backend"])
"""


def screen(followups: bool) -> AppTest:
    at = AppTest.from_string(SCRIPT.format(followups=followups), default_timeout=60)
    at.run()
    assert not at.exception
    at.button(key="g-submit").click().run()
    assert not at.exception
    return at


def test_the_screen_lists_follow_ups_and_runs_a_chosen_one() -> None:
    at = screen(True)
    assert "Suggested next questions" in "\n".join(m.value for m in at.markdown)
    first = at.session_state[LAST_RESPONSE]
    buttons = [b for b in at.button if str(b.key).startswith("fu-")]
    assert [b.label for b in buttons] == [s.question for s in first.follow_ups.suggestions]
    buttons[0].click().run()
    assert not at.exception
    nxt = at.session_state[LAST_RESPONSE]
    assert nxt.outcome == "answered" and nxt.request_id != first.request_id
    assert nxt.follow_ups.current_plan_id == first.follow_ups.suggestions[0].plan_id
    # the session remembers answered plans (ids only), so the first question is not re-offered
    asked = at.session_state["analyst_asked_plans"]
    assert first.follow_ups.current_plan_id in asked
    shown = [b.label for b in at.button if str(b.key).startswith("fu-")]
    assert first.follow_ups.suggestions[0].question not in shown


def test_the_screen_is_unchanged_when_the_feature_is_off() -> None:
    at = screen(False)
    assert "Suggested next questions" not in "\n".join(m.value for m in at.markdown)
    assert not [b for b in at.button if str(b.key).startswith("fu-")]
