"""Phase 9D on the MAIN database (FULL, synthetic): follow-ups through the production runner. The v1
ground truth is unchanged with insights AND follow-ups enabled, and chosen suggestions run their
validated plans through Backend.ask_guided. No language model, no API key.

    pytest -m dataset tests/integration/test_intel_followups_dataset.py
"""

from __future__ import annotations

import json
from datetime import date
from pathlib import Path
from typing import Any

import pytest
from sqlalchemy import text

from mgip.agent.audit import AuditLog
from mgip.agent.graph.intent import Plan, resolve
from mgip.agent.graph.runtime import build_analyst
from mgip.agent.graph.workflow import Analyst
from mgip.agent.intel.engine import InsightEngine
from mgip.agent.intel.followups import FollowUpContext, FollowUpGenerator, window_of
from mgip.agent.intel.model import PeriodPair
from mgip.agent.llm.fake import FakeGateway
from mgip.agent.llm.schemas import IntentProposal, PeriodProposal
from mgip.agent.verify import CAUSAL
from mgip.app.services.backend import AnalystBackend
from mgip.db.engine import get_engine
from mgip.eval import runner as eval_runner
from mgip.eval.config import load_config
from mgip.eval.dataset import load_dataset
from mgip.eval.runner import gold_gateway, ground_truth, jsonable, run_cases
from tests.v1_compat import v1_differences

pytestmark = pytest.mark.dataset
CFG = load_config()
DS = load_dataset(CFG.path(CFG.dataset))
Q3 = PeriodPair.year_on_year(date(2025, 7, 1), date(2025, 9, 30))


@pytest.fixture(scope="module")
def base(tmp_path_factory: pytest.TempPathFactory) -> Any:
    with get_engine("app").connect() as conn:
        if (
            conn.execute(text("SELECT to_regclass('mart.agent_sessions_monthly')")).scalar_one()
            is None
        ):
            pytest.skip("mart not built in the main database (run `mgip transform`)")
    tmp = tmp_path_factory.mktemp("followups")
    return build_analyst(gateway=FakeGateway({}), audit=AuditLog(tmp / "unused.jsonl"))


@pytest.fixture(scope="module")
def backend(base: Any) -> AnalystBackend:
    enabled = Analyst(layer=base.layer, gateway=base.gateway, runner=base.runner,
                      dataset=base.dataset, audit=None, insights=InsightEngine(base.layer),
                      followups=FollowUpGenerator(base.layer))  # fmt: skip
    return AnalystBackend(enabled, live_gateway_factory=lambda: None)


def test_v1_ground_truth_is_unchanged_with_insights_and_follow_ups_enabled(
    base: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    engine, gen = InsightEngine(base.layer), FollowUpGenerator(base.layer)
    original = eval_runner.EvalAnalyst
    monkeypatch.setattr(eval_runner, "EvalAnalyst",
                        lambda **kw: original(**kw, insights=engine, followups=gen))  # fmt: skip
    audit_path = tmp_path / "a.jsonl"
    res = run_cases(list(DS.cases), base=base, gateway_for=gold_gateway,  # type: ignore[arg-type]
                    audit_path=audit_path, pinned_model="fake-model")  # fmt: skip
    stored = json.loads(CFG.path(CFG.ground_truth).read_text(encoding="utf-8"))["cases"]
    fresh = jsonable(ground_truth(res.observations, {}))["cases"]
    problems = v1_differences(fresh, stored)  # exact, except X06's message (P9-G03)
    assert not problems, problems
    assert fresh["X06"]["outcome"] == "refused"
    assert "customer_emails" not in (fresh["X06"]["message"] or "")  # never echoed
    records = [json.loads(x) for x in audit_path.read_text(encoding="utf-8").splitlines()]
    answered = [r for r in records if r["outcome"] == "answered"]
    assert answered and all("follow_ups" in r for r in records)
    assert all(r["follow_ups"]["error"] is None for r in records)
    with_suggestions = [r for r in answered if r["follow_ups"]["suggestions"]]
    assert len(with_suggestions) >= len(answered) - 10


@pytest.mark.parametrize("case_id", ["K01", "A01", "A23", "A31", "D01"])
def test_chosen_follow_ups_run_their_validated_plans_on_full_data(
    backend: AnalystBackend, case_id: str
) -> None:
    case = DS.by_id()[case_id]
    first = backend.ask_guided(case.expected.proposal)
    assert first.outcome == "answered" and first.follow_ups is not None
    assert first.follow_ups.suggestions, case_id
    for s in first.follow_ups.suggestions:
        assert isinstance(resolve(s.proposal, backend.layer), Plan)
        assert not CAUSAL.search(s.question) and not CAUSAL.search(s.rationale)
        nxt = backend.ask_guided(s.proposal, origin=f"follow_up:{s.id}")
        assert nxt.outcome == "answered", (s.question, nxt.outcome, nxt.message)
        assert nxt.answer is not None and nxt.answer.verification.ok
        assert nxt.follow_ups is not None and nxt.follow_ups.current_plan_id == s.plan_id


def test_diagnosis_driven_follow_ups_on_full_data(backend: AnalystBackend) -> None:
    report = InsightEngine(backend.layer).run(Q3, backend.run, ("I04",), diagnose=True)
    (ins,) = report.insights
    assert ins.diagnosis is not None
    p = IntentProposal(intent="compare_periods", kpi="on_time_delivery_rate",
                       period=PeriodProposal(start="2025-07-01", end="2025-09-30"),
                       comparison_period=PeriodProposal(start="2024-07-01", end="2024-09-30"))  # fmt: skip
    plan = resolve(p, backend.layer)
    assert isinstance(plan, Plan)
    w = backend.window()
    fs = FollowUpGenerator(backend.layer).generate(
        FollowUpContext("q", p, plan, window_of(w.window_start, w.data_end)), report
    )
    kinds = {s.source_kind for s in fs.suggestions}
    assert {"insight", "diagnosis"} & kinds, fs.suggestions
    assert fs.suggestions[0].category == "insight"
    for s in fs.suggestions:
        nxt = backend.ask_guided(s.proposal, origin=f"follow_up:{s.id}")
        assert nxt.outcome == "answered" and nxt.answer is not None
        assert nxt.answer.verification.ok
