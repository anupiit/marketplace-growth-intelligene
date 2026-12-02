"""Phase 7H metered gateway: limits hold for every attempt, including retries and resumed runs."""

from __future__ import annotations

import json
from decimal import Decimal
from pathlib import Path

import pytest

from mgip.agent.errors import ErrorCode
from mgip.agent.graph.workflow import Analyst
from mgip.agent.llm.base import LlmRequest
from mgip.agent.llm.errors import LlmError
from mgip.agent.llm.fake import FakeGateway
from mgip.agent.llm.schemas import IntentProposal, NarrativeDraft
from mgip.eval.config import load_config
from mgip.eval.cost import BudgetExceeded, CostLedger
from mgip.eval.dataset import load_dataset
from mgip.eval.gateway import MeteredGateway
from mgip.eval.runner import completed_cases, ledger_guard, run_cases
from tests.unit.agent.analysis_fixtures import layer
from tests.unit.app.fakes import WINDOW, FakeRunner
from tests.unit.eval.test_eval_cost import PRICE, budget

REQ = LlmRequest("intent", "system " * 50, "ctx", "<question>q</question>", "low")
TIMEOUT = LlmError(ErrorCode.E_LLM_TIMEOUT, "t")
CFG = load_config()
DS = load_dataset(CFG.path(CFG.dataset))


def fake(script: dict[str, list[object]]) -> FakeGateway:
    g = FakeGateway(script)
    g.model = "m"
    return g


def test_records_prompt_size_usage_and_the_validated_intent() -> None:
    gw = MeteredGateway(
        FakeGateway({"intent": [IntentProposal(intent="kpi_value", kpi="gmv")]}),
        pinned_model="anything",
    )
    gw.decide(REQ, IntentProposal)
    (a,) = gw.meter.attempts
    assert a.ok and a.purpose == "intent" and a.prompt_chars > len(REQ.system_stable)
    assert a.est_input_tokens == -(-a.prompt_chars // 3) + 300
    assert gw.meter.intent.kpi == "gmv"
    assert gw.meter.calls == 1


def test_every_retry_is_reserved_and_a_failed_attempt_keeps_its_worst_case() -> None:
    led = CostLedger.open(None, budget(), PRICE, "B")
    gw = MeteredGateway(
        fake({"intent": [TIMEOUT, IntentProposal(intent="clarify")]}), pinned_model="m", ledger=led
    )
    gw.decide(REQ, IntentProposal)
    assert [a.ok for a in gw.meter.attempts] == [False, True]
    assert gw.meter.calls == 1  # one decision, two attempts -> one retry
    est = gw.meter.attempts[0].est_input_tokens
    worst = (Decimal(est) * PRICE.cache_write_5m + Decimal(4096) * PRICE.output) / Decimal(10**6)
    assert Decimal(gw.meter.attempts[0].charged_usd or "0") == worst
    ok = (Decimal(100) * PRICE.input + Decimal(20) * PRICE.output) / Decimal(10**6)  # fake usage
    assert Decimal(led.overall.usd) == worst + ok
    assert led.overall.attempts == 2 and led.overall.failed_attempts == 1
    assert led.pending == {}


def test_retries_cannot_bypass_the_attempt_limit() -> None:
    led = CostLedger.open(None, budget(attempts=2), PRICE, "B")
    inner = fake({"intent": [TIMEOUT, TIMEOUT, TIMEOUT]})  # production policy allows 3 attempts
    gw = MeteredGateway(inner, pinned_model="m", ledger=led)
    with pytest.raises(BudgetExceeded, match="attempts 3 > 2"):
        gw.decide(REQ, IntentProposal)
    assert len(inner.calls) == 2  # the third attempt was never sent
    assert led.overall.attempts == 2


def test_retries_cannot_bypass_the_spend_stop() -> None:
    # each failed attempt is reserved at about 4.97 INR (worst case); the stage stop allows two
    led = CostLedger.open(None, budget(stage_stop="11"), PRICE, "B")
    inner = fake({"intent": [TIMEOUT, TIMEOUT, TIMEOUT]})
    gw = MeteredGateway(inner, pinned_model="m", ledger=led)
    with pytest.raises(BudgetExceeded, match="stage B"):
        gw.decide(REQ, IntentProposal)
    assert len(inner.calls) == 2
    assert budget().to_inr(Decimal(led.overall.usd)) <= Decimal(11)


def test_budget_is_checked_before_the_provider_is_called() -> None:
    inner = fake({"intent": [IntentProposal(intent="clarify")]})
    led = CostLedger.open(None, budget(stage_stop="0.01"), PRICE, "B")
    gw = MeteredGateway(inner, pinned_model="m", ledger=led)
    with pytest.raises(BudgetExceeded):
        gw.decide(REQ, IntentProposal)
    assert inner.calls == []  # nothing was sent
    assert led.overall.attempts == 0


def test_a_different_model_is_refused_when_spending_is_possible() -> None:
    inner = FakeGateway({})
    inner.model = "claude-other"
    with pytest.raises(ValueError, match="no silent model switch"):
        MeteredGateway(
            inner,
            pinned_model="claude-sonnet-5-5",
            ledger=CostLedger.open(None, budget(), PRICE, "B"),
        )


def test_skipped_purpose_is_never_sent_or_charged() -> None:
    inner = fake({"narrate": [NarrativeDraft(direct_answer="x")]})
    led = CostLedger.open(None, budget(), PRICE, "B")
    gw = MeteredGateway(inner, pinned_model="m", ledger=led, skip_purposes=frozenset({"narrate"}))
    req = LlmRequest("narrate", "s", "", "u", "medium")
    with pytest.raises(LlmError) as e:
        gw.decide(req, NarrativeDraft)
    assert e.value.code is ErrorCode.E_LLM_CONFIG
    assert inner.calls == [] and gw.meter.attempts == [] and led.overall.attempts == 0


# ---------------------------------------------------------------------------- whole runs
def _base() -> Analyst:
    return Analyst(
        layer=layer(), gateway=FakeGateway({}), runner=FakeRunner(), dataset=lambda: WINDOW
    )


def test_a_stopped_run_is_not_continued_by_the_analyst_fallbacks(tmp_path: Path) -> None:
    """BudgetExceeded is not an LlmError: neither the retry policy nor the analyst's deterministic
    fallback can swallow it. The run stops and the remaining cases are marked not run."""
    cases = DS.select(["K01", "K02", "K03", "K04"])
    led = CostLedger.open(None, budget(attempts=3), PRICE, "B")

    def gw(c: object) -> FakeGateway:
        return fake({"intent": [c.expected.proposal], "narrate": [TIMEOUT] * 3})  # type: ignore[attr-defined]

    res = run_cases(
        cases,
        base=_base(),
        gateway_for=gw,
        audit_path=tmp_path / "a.jsonl",
        pinned_model="m",
        ledger=led,
    )
    assert res.stopped is not None and "attempts" in res.stopped
    assert led.overall.attempts == 3  # never more than the limit
    assert [o.outcome for o in res.observations][-1] == "not_run"
    assert sum(o.outcome == "not_run" for o in res.observations) >= 3


def test_resume_skips_finished_cases_and_keeps_the_spent_budget(tmp_path: Path) -> None:
    run = tmp_path / "live-C-r1-20260101T000000Z"
    run.mkdir()
    rows = [("K01", "answered"), ("K02", "error"), ("K03", "not_run"), ("K04", "harness_error")]
    run.joinpath("cases.jsonl").write_text(
        "\n".join(json.dumps({"observation": {"case_id": c, "outcome": o}}) for c, o in rows),
        encoding="utf-8",
    )
    assert completed_cases(run) == {"K01", "K02"}  # finished (an error was a real, paid attempt)
    ledger = tmp_path / "ledger.json"
    with pytest.raises(RuntimeError, match=r"ledger .* is missing"):
        ledger_guard(tmp_path, ledger)  # deleting the ledger cannot reset the budget
    CostLedger.open(ledger, budget(), PRICE, "C")
    ledger_guard(tmp_path, ledger)  # restored: allowed


def test_live_stage_is_locked_and_never_builds_a_provider(monkeypatch: pytest.MonkeyPatch) -> None:
    from mgip.agent import llm  # noqa: PLC0415
    from mgip.eval import __main__ as cli  # noqa: PLC0415

    def boom(*_a: object, **_k: object) -> None:
        raise AssertionError("a provider gateway was requested")

    monkeypatch.setattr(llm, "get_gateway", boom)
    for stage in ("B", "C", "D"):
        assert cli.main(["live", "--stage", stage]) == 2
        assert cli.main(["live", "--stage", stage, "--approve", stage]) == 2  # not in the config


def test_a_ledger_write_failure_stops_the_whole_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from mgip.eval import cost  # noqa: PLC0415

    cases = DS.select(["K01", "K02", "K03"])
    led = CostLedger.open(tmp_path / "ledger.json", budget(), PRICE, "B")
    monkeypatch.setattr(cost, "SAVE_BACKOFF_S", 0.0)
    monkeypatch.setattr(Path, "replace", lambda *_a: (_ for _ in ()).throw(PermissionError(5, "x")))

    def gw(c: object) -> FakeGateway:
        return fake({"intent": [c.expected.proposal], "narrate": [TIMEOUT] * 3})  # type: ignore[attr-defined]

    res = run_cases(
        cases,
        base=_base(),
        gateway_for=gw,
        audit_path=tmp_path / "a.jsonl",
        pinned_model="m",
        ledger=led,
    )
    assert res.stopped is not None and "could not be written" in res.stopped
    assert all(o.outcome == "not_run" for o in res.observations)  # never "harness_error, continue"
