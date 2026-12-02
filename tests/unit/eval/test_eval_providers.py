"""Phase 7H provider readiness of the evaluation: a Claude or Gemini pin, checked offline."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
import yaml
from pydantic import SecretStr

from mgip.agent.llm import anthropic as anthropic_gateway
from mgip.agent.llm import gemini as gemini_gateway
from mgip.config.settings import get_settings
from mgip.eval.config import DEFAULT_CONFIG, load_config
from mgip.eval.dataset import load_dataset
from mgip.eval.preflight import preflight, summary

CFG = load_config()
DS = load_dataset(CFG.path(CFG.dataset))


def write_config(tmp_path: Path, **changes: Any) -> Path:
    raw = yaml.safe_load(DEFAULT_CONFIG.read_text(encoding="utf-8"))
    raw.update(changes)
    for k in ("dataset", "ground_truth", "results_dir", "ledger"):
        raw[k] = str(CFG.path(Path(raw[k])))
    raw["ledger"] = str(tmp_path / "ledger.json")
    raw["results_dir"] = str(tmp_path / "results")
    p = tmp_path / "config.yaml"
    p.write_text(yaml.safe_dump(raw), encoding="utf-8")
    return p


def items(checks: list[Any]) -> dict[str, bool]:
    return {c.item: c.ok for c in checks}


def test_repository_state_needs_only_the_owner_items() -> None:
    s = get_settings().model_copy(
        update={"llm_provider": CFG.provider, "llm_model": CFG.model, "anthropic_api_key": None}
    )
    ready, owner, other = summary(preflight(CFG, s, DS.sha256, "B"))
    assert not ready
    assert set(owner) == {"api_key", "stage_approved"}  # nothing else is missing
    assert other == []


def test_with_key_and_approval_the_checklist_is_complete(tmp_path: Path) -> None:
    cfg = load_config(write_config(tmp_path, approved_stages=["B"]))
    s = get_settings().model_copy(
        update={"llm_provider": "anthropic", "llm_model": cfg.model,
                "anthropic_api_key": SecretStr("dummy")}
    )  # fmt: skip
    ready, owner, other = summary(preflight(cfg, s, DS.sha256, "B"))
    assert ready and owner == [] and other == []


def test_a_gemini_pin_is_accepted_and_reports_what_it_still_needs(tmp_path: Path) -> None:
    cfg = load_config(write_config(tmp_path, provider="gemini", model="gemini-offline-test"))
    s = get_settings().model_copy(
        update={"llm_provider": "gemini", "llm_model": "gemini-offline-test",
                "gemini_api_key": None}
    )  # fmt: skip
    ready, owner, other = summary(preflight(cfg, s, DS.sha256, "B"))
    assert not ready
    # no Gemini prices are invented: they must be added from the official price list
    assert set(owner) == {"api_key", "stage_approved", "pricing"}
    assert other == []
    with pytest.raises(ValueError, match="no pricing configured"):
        _ = cfg.model_pricing


def test_a_mismatched_pin_is_rejected_when_the_config_loads(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="is not a gemini model"):
        load_config(write_config(tmp_path, provider="gemini", model="claude-sonnet-5-5"))


def test_settings_that_differ_from_the_pin_block_a_live_run() -> None:
    s = get_settings().model_copy(
        update={"llm_provider": "gemini", "llm_model": "gemini-x", "gemini_api_key": SecretStr("d")}
    )
    got = items(preflight(CFG, s, DS.sha256, "B"))
    assert got["provider_matches"] is False and got["model_matches"] is False
    _, _, other = summary(preflight(CFG, s, DS.sha256, "B"))
    assert {"provider_matches", "model_matches"} <= set(other)


def test_eval_output_cap_equals_every_gateway_cap() -> None:
    cap = CFG.estimation.max_output_tokens_per_request
    assert cap == anthropic_gateway.MAX_OUTPUT_TOKENS == gemini_gateway.MAX_OUTPUT_TOKENS


def test_preflight_never_builds_a_client(monkeypatch: pytest.MonkeyPatch) -> None:
    from mgip.agent import llm  # noqa: PLC0415
    from mgip.eval import __main__ as cli  # noqa: PLC0415

    def boom(*_a: object, **_k: object) -> None:
        raise AssertionError("a provider gateway was requested")

    monkeypatch.setattr(llm, "get_gateway", boom)
    assert cli.main(["preflight", "--stage", "B"]) == 0  # owner items missing, nothing else


@pytest.mark.parametrize("provider", ["anthropic", "gemini"])
def test_rehearsal_through_each_real_sdk_with_a_mock_transport(
    provider: str, tmp_path: Path
) -> None:
    """Real gateway + SDK, mock HTTP, fake runner (no database): every case resolves as labelled,
    every answer verifies, and the throwaway ledger settles every attempt."""
    pytest.importorskip("google.genai")
    from mgip.agent.graph.workflow import Analyst  # noqa: PLC0415
    from mgip.agent.llm.fake import FakeGateway  # noqa: PLC0415
    from mgip.eval.cost import CostLedger  # noqa: PLC0415
    from mgip.eval.rehearsal import MockModel, factory, rehearsal_gateway  # noqa: PLC0415
    from mgip.eval.runner import run_cases  # noqa: PLC0415
    from tests.unit.agent.analysis_fixtures import layer  # noqa: PLC0415
    from tests.unit.app.fakes import WINDOW, FakeRunner  # noqa: PLC0415

    filtered = ("top_category", "seller_id", "dimension_value")  # the fake runner ignores filters
    from mgip.agent.graph.intent import Plan, resolve  # noqa: PLC0415

    def needs_database(c: Any) -> bool:
        """Outcomes decided by the real data: empty results, and refusals that come from the 7C
        parameter checks against the data window (covered by the database-backed rehearsal)."""
        execution_refusal = c.expected.outcome == "refused" and isinstance(
            resolve(c.expected.proposal, layer()), Plan
        )
        return c.expected.outcome == "no_data" or execution_refusal

    cases = [
        c
        for c in DS.cases
        if not needs_database(c) and not any(getattr(c.expected.proposal, f) for f in filtered)
    ]
    mock = MockModel(provider, cases)
    gw = rehearsal_gateway(provider, mock, get_settings())
    ledger = None
    if gw.model in CFG.pricing:
        ledger = CostLedger.open(tmp_path / "ledger.json", CFG.budget, CFG.pricing[gw.model], "C")
    base = Analyst(
        layer=layer(), gateway=FakeGateway({}), runner=FakeRunner(), dataset=lambda: WINDOW
    )
    res = run_cases(
        cases,
        base=base,
        gateway_for=factory(gw),
        audit_path=tmp_path / "a.jsonl",
        pinned_model=gw.model,
        ledger=ledger,
    )
    assert res.stopped is None
    for c, o in zip(cases, res.observations, strict=True):
        assert o.outcome in c.expected.outcomes, (c.id, o.outcome, o.code)
        if o.outcome == "answered":
            assert o.verified is True, c.id
    assert mock.purposes["intent"] == len(cases)
    if ledger is not None:
        assert ledger.pending == {} and ledger.overall.attempts == mock.requests
