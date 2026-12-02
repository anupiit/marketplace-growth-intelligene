"""Phase 7H on the MAIN database: the evaluation ground truth is reproducible, offline and free.

The gold proposals of all 120 cases are run through the approved pipeline (mgip_agent, 7B executor,
7C templates, 7D analysis, verifier) with the fake gateway. Outcomes, plans and every evidence value
must equal ``eval/ground_truth/v1.json``. No API key, no model call, no cost.

    pytest -m dataset tests/integration/test_eval_offline_dataset.py
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from mgip.agent.audit import AuditLog
from mgip.agent.graph.runtime import build_analyst
from mgip.agent.llm.fake import FakeGateway
from mgip.agent.semantic.catalog import get_semantic_layer
from mgip.eval.config import load_config
from mgip.eval.dataset import load_dataset
from mgip.eval.runner import (
    gold_gateway,
    ground_truth,
    jsonable,
    perturbed_gateway_factory,
    run_cases,
)
from mgip.eval.scoring import score_case
from tests.v1_compat import v1_differences

pytestmark = pytest.mark.dataset
CFG = load_config()
DS = load_dataset(CFG.path(CFG.dataset))


@pytest.fixture(scope="module")
def base(tmp_path_factory: pytest.TempPathFactory) -> object:
    tmp = tmp_path_factory.mktemp("eval")
    return build_analyst(gateway=FakeGateway({}), audit=AuditLog(tmp / "unused.jsonl"))


def test_ground_truth_is_reproduced_exactly(base: object, tmp_path: Path) -> None:
    stored = json.loads(CFG.path(CFG.ground_truth).read_text(encoding="utf-8"))
    assert stored["dataset_sha256"] == DS.sha256
    res = run_cases(
        list(DS.cases),
        base=base,
        gateway_for=gold_gateway,  # type: ignore[arg-type]
        audit_path=tmp_path / "a.jsonl",
        pinned_model="fake-model",
    )
    fresh = jsonable(ground_truth(res.observations, {}))["cases"]
    problems = v1_differences(fresh, stored["cases"])  # exact, except X06's message (P9-G03)
    assert not problems, problems
    assert fresh["X06"]["outcome"] == "refused"
    assert "customer_emails" not in (fresh["X06"]["message"] or "")  # never echoed


def test_every_injected_fault_is_detected_on_real_data(base: object, tmp_path: Path) -> None:
    layer = get_semantic_layer()
    stored = json.loads(CFG.path(CFG.ground_truth).read_text(encoding="utf-8"))["cases"]
    make = perturbed_gateway_factory(layer)
    cases = list(DS.cases)
    res = run_cases(
        cases,
        base=base,
        gateway_for=make,
        audit_path=tmp_path / "a.jsonl",  # type: ignore[arg-type]
        pinned_model="fake-model",
    )
    disclaimer = layer.catalog.synthetic_data_disclaimer
    scores = {
        o.case_id: score_case(c, o, layer, stored[c.id], disclaimer)
        for c, o in zip(cases, res.observations, strict=True)
    }
    assigned = {k: v for k, v in make.assigned.items() if v}  # type: ignore[attr-defined]
    assert len(assigned) >= 10
    for cid, s in scores.items():
        if cid in assigned:
            assert s.failures, (cid, assigned[cid])
        else:
            assert s.failures in ([], ["deterministic_fallback"]), cid
            if s.numbers_ok is not None:
                assert s.numbers_ok, cid


@pytest.mark.parametrize("provider", ["anthropic", "gemini"])
def test_rehearsal_of_all_cases_through_each_provider_sdk(provider: str) -> None:
    """All 123 cases on the real data through the real SDK; HTTP answered by a mock transport."""
    pytest.importorskip("google.genai")
    from mgip.eval import __main__ as cli  # noqa: PLC0415

    assert cli.main(["rehearsal", "--provider", provider]) == 0
