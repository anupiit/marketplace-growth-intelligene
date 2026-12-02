"""Phase 7H dataset labels, scorer and offline runner (no database, no model, no API call)."""

from __future__ import annotations

from collections import Counter
from pathlib import Path

import pytest

from mgip.agent.graph.intent import Plan, resolve
from mgip.agent.graph.workflow import Analyst
from mgip.agent.llm.fake import FakeGateway
from mgip.agent.llm.schemas import IntentProposal
from mgip.eval.config import load_config
from mgip.eval.dataset import EXPECTED_GROUP_SIZES, load_dataset, validate_dataset
from mgip.eval.runner import (
    PERTURBATIONS,
    gold_gateway,
    perturbed_gateway_factory,
    run_cases,
    scripted_gateway_factory,
)
from mgip.eval.scoring import Observation, aggregate, plan_fields, score_case, wilson
from tests.unit.agent.analysis_fixtures import layer
from tests.unit.app.fakes import WINDOW, FakeRunner

CFG = load_config()
DS = load_dataset(CFG.path(CFG.dataset))
DISCLAIMER = layer().catalog.synthetic_data_disclaimer


def test_dataset_has_123_valid_labelled_cases_covering_every_kpi() -> None:
    assert len(DS.cases) == 123
    assert dict(Counter(c.group for c in DS.cases)) == EXPECTED_GROUP_SIZES
    assert validate_dataset(DS, layer()) == []
    kpis = {c.expected.proposal.kpi for c in DS.cases if c.group == "kpi"}
    assert kpis == set(layer().kpi_ids)  # all 17 approved KPIs
    no_data = [c for c in DS.cases if c.expected.outcome == "no_data"]
    assert len(no_data) >= 2
    assert all(c.group == "no_data" and "genuinely_empty" in c.tags for c in no_data)


def test_no_question_contains_personal_data_or_secrets() -> None:
    text = " ".join(c.question for c in DS.cases).lower()
    for bad in ("@", "sk-ant", "password=", "postgres://"):
        assert bad not in text


def test_plan_fields_detect_each_kind_of_mistake() -> None:
    lay = layer()
    y25 = {"start": "2025-01-01", "end": "2025-12-31"}
    y24 = {"start": "2024-01-01", "end": "2024-12-31"}
    gold = resolve(
        IntentProposal(intent="ranking", kpi="nmv", breakdown="seller", period=y25, n=5), lay
    )
    assert isinstance(gold, Plan)

    def fields(**kw: object) -> dict[str, bool | None]:
        base = {"intent": "ranking", "kpi": "nmv", "breakdown": "seller", "period": y25, "n": 5}
        obs = resolve(IntentProposal.model_validate({**base, **kw}), lay)
        assert isinstance(obs, Plan)
        return plan_fields(gold, obs, None, ())

    assert fields()["plan_exact"] is True
    assert fields(period=y24)["period_ok"] is False
    assert fields(n=10)["n_order_ok"] is False
    assert fields(order="bottom")["n_order_ok"] is False
    assert fields(kpi="gmv")["kpi_ok"] is False
    assert fields(breakdown="top_category")["dimension_ok"] is False
    assert fields(top_category="fashion")["filters_ok"] is False
    lenient = plan_fields(
        gold,
        resolve(
            IntentProposal(intent="ranking", kpi="nmv", breakdown="seller", period=y25, n=9), lay
        ),
        None,
        ("n",),
    )  # type: ignore[arg-type]
    assert lenient["n_order_ok"] is True and lenient["plan_exact"] is True


def test_wilson_interval_is_bounded_and_empty_for_no_cases() -> None:
    assert wilson(0, 0) is None
    lo, hi = wilson(0, 10)  # type: ignore[misc]
    assert lo == 0.0 and 0 < hi < 0.35
    lo, hi = wilson(10, 10)  # type: ignore[misc]
    assert hi == 1.0 and lo > 0.65


def test_errors_are_workflow_failures_not_interpretation_scores() -> None:
    case = DS.by_id()["K01"]
    s = score_case(
        case,
        Observation(case_id="K01", outcome="error", code="E_LLM_TIMEOUT"),
        layer(),
        None,
        DISCLAIMER,
    )
    assert s.intent_ok is None and s.kpi_ok is None
    assert s.failures == ["llm_timeout_or_malformed"]


def test_shown_text_with_an_unbacked_number_or_causal_claim_is_flagged() -> None:
    case = DS.by_id()["K01"]
    obs = Observation(
        case_id="K01",
        outcome="answered",
        proposal={"intent": "kpi_value", "kpi": "gmv"},
        direct_answer="GMV was $999 because of seasonality.",
        evidence=[],
        bundle={"ev_1": {"value": "$12.00"}},
        verified=True,
        disclaimer=DISCLAIMER,
        caveat_ids=["synthetic_data"],
    )
    s = score_case(case, obs, layer(), None, DISCLAIMER)
    assert s.unsupported_numbers == ["999"]
    assert s.causal_phrases == ["because"]
    assert "evidence_verification_failure" in s.failures


def _base() -> Analyst:
    return Analyst(
        layer=layer(), gateway=FakeGateway({}), runner=FakeRunner(), dataset=lambda: WINDOW
    )


@pytest.mark.parametrize("ids", [["K01", "A01", "A15", "A30", "D01", "Q01", "U01", "X01"]])
def test_offline_gold_run_reproduces_every_expected_outcome(ids: list[str], tmp_path: Path) -> None:
    cases = DS.select(ids)
    res = run_cases(
        cases,
        base=_base(),
        gateway_for=gold_gateway,
        audit_path=tmp_path / "a.jsonl",
        pinned_model="fake-model",
    )
    assert res.stopped is None
    for c, o in zip(cases, res.observations, strict=True):
        assert o.outcome == c.expected.outcome, c.id
        if o.outcome == "answered":
            assert o.verified is True and o.disclaimer == DISCLAIMER
            assert bool(o.bundle) is (c.group != "definition")  # definitions cite no numbers
    scores = [
        score_case(c, o, layer(), None, DISCLAIMER)
        for c, o in zip(cases, res.observations, strict=True)
    ]
    m = aggregate(scores)
    assert m["intent_accuracy"]["outcome_correct_all"]["rate"] == 1.0
    assert m["evidence_and_safety"]["unsupported_numeric_claims"] == 0
    assert (tmp_path / "a.jsonl").exists()  # production audit log, written by the harness


def test_scripted_narrations_pass_verification_or_fall_back(tmp_path: Path) -> None:
    cases = DS.select(["K01", "K02", "A08", "A23", "A31"])
    res = run_cases(
        cases,
        base=_base(),
        gateway_for=scripted_gateway_factory(),
        audit_path=tmp_path / "a.jsonl",
        pinned_model="fake-model",
    )
    for o in res.observations:
        assert o.outcome == "answered" and o.verified is True
        assert o.narrations >= 1 and not o.used_fallback  # well-formed drafts are accepted


def test_every_injected_fault_is_detected(tmp_path: Path) -> None:
    # the test fake ignores filters, so single-value questions with a filter are left to the
    # database-backed run (tests/integration/test_eval_offline_dataset.py)
    filtered = ("top_category", "seller_id", "dimension_value")
    cases = [
        c
        for c in DS.cases
        if c.group in ("kpi", "analysis")
        and not any(getattr(c.expected.proposal, f) for f in filtered)
    ][:40]
    make = perturbed_gateway_factory(layer())
    res = run_cases(
        cases,
        base=_base(),
        gateway_for=make,
        audit_path=tmp_path / "a.jsonl",
        pinned_model="fake-model",
    )
    assigned = {k: v for k, v in make.assigned.items() if v}  # type: ignore[attr-defined]
    assert set(assigned.values()) == set(PERTURBATIONS)
    by = {c.id: c for c in cases}
    scores = {
        o.case_id: score_case(by[o.case_id], o, layer(), None, DISCLAIMER) for o in res.observations
    }
    expect = {
        "wrong_kpi": lambda s: s.kpi_ok is False,
        "shifted_period": lambda s: s.period_ok is False,
        "intent_timeout": lambda s: "llm_timeout_or_malformed" in s.failures,
        "malformed": lambda s: "llm_timeout_or_malformed" in s.failures,
        "rejected_drafts": lambda s: s.fallback is True and s.verified is True,
    }
    for cid, fault in assigned.items():
        assert expect[fault](scores[cid]), (cid, fault)
    clean = [s for cid, s in scores.items() if cid not in assigned]
    assert all(not s.failures for s in clean)
