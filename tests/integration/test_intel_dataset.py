"""Phase 9B on the MAIN database (FULL, synthetic): the insight engine through the production runner
(Phase 7C templates as mgip_agent behind the 7B validator). No language model, no API key.

    pytest -m dataset tests/integration/test_intel_dataset.py
"""

from __future__ import annotations

import json
from datetime import date
from pathlib import Path
from typing import Any

import pytest
from sqlalchemy import text

from mgip.agent.audit import AuditLog
from mgip.agent.graph.runtime import build_analyst
from mgip.agent.intel.engine import InsightEngine
from mgip.agent.intel.model import PeriodPair
from mgip.agent.llm.fake import FakeGateway
from mgip.db.engine import get_engine
from mgip.eval import runner as eval_runner
from mgip.eval.config import load_config
from mgip.eval.dataset import load_dataset
from mgip.eval.runner import gold_gateway, ground_truth, jsonable, run_cases
from tests.v1_compat import v1_differences

pytestmark = pytest.mark.dataset
CFG = load_config()
DS = load_dataset(CFG.path(CFG.dataset))
Y2025 = PeriodPair.year_on_year(date(2025, 1, 1), date(2025, 12, 31))
Q3_2025 = PeriodPair.year_on_year(date(2025, 7, 1), date(2025, 9, 30))


@pytest.fixture(scope="module")
def base(tmp_path_factory: pytest.TempPathFactory) -> Any:
    app = get_engine("app")
    with app.connect() as conn:
        if (
            conn.execute(text("SELECT to_regclass('mart.agent_sessions_monthly')")).scalar_one()
            is None
        ):
            pytest.skip("mart not built in the main database (run `mgip transform`)")
    tmp = tmp_path_factory.mktemp("intel")
    return build_analyst(gateway=FakeGateway({}), audit=AuditLog(tmp / "unused.jsonl"))


def test_full_run_is_verified_and_deterministic(base: Any) -> None:
    eng = InsightEngine(base.layer)
    a, b = eng.run(Y2025, base.runner), eng.run(Y2025, base.runner)
    assert len(a.outcomes) == 7
    assert [(o.rule_id, o.status, o.measures) for o in a.outcomes] == [
        (o.rule_id, o.status, o.measures) for o in b.outcomes
    ]
    assert all(o.status in ("fired", "not_fired", "not_assessed") for o in a.outcomes)
    for ins in a.insights:
        assert ins.verification.ok and set(ins.evidence_ids) <= set(a.bundle.items)
    assert a.to_markdown() == b.to_markdown()


def test_engine_values_equal_the_approved_aggregate(base: Any) -> None:
    report = InsightEngine(base.layer).run(Y2025, base.runner, ("I01",))
    gmv = {
        e.period.label: e.value
        for e in report.bundle.items.values()
        if e.operation == "value" and e.metric_id == "gmv" and e.period is not None
    }
    with get_engine("app").connect() as conn:
        g25, g24 = conn.execute(text(
            "SELECT sum(gmv) FILTER (WHERE date_key BETWEEN '2025-01-01' AND '2025-12-31'), "
            "sum(gmv) FILTER (WHERE date_key BETWEEN '2024-01-01' AND '2024-12-31') "
            "FROM mart.agg_daily_kpis")).one()  # fmt: skip
    assert gmv == {"2025-01-01 to 2025-12-31": g25, "2024-01-01 to 2024-12-31": g24}


def test_a_calibrated_example_fires_and_its_changes_reconcile(base: Any) -> None:
    report = InsightEngine(base.layer).run(Q3_2025, base.runner, ("I04",))
    (o,) = report.outcomes
    assert o.status == "fired" and o.insight is not None, o.reason
    assert "carrier_d" in o.insight.segments
    for i in o.insight.evidence_ids:
        ev = report.bundle.items[i]
        if ev.operation == "change_abs":
            prev, cur = (report.bundle.items[x] for x in ev.inputs)
            assert ev.value == cur.value - prev.value  # type: ignore[operator]
            assert ev.assessment == "deterioration"


def test_v1_ground_truth_is_unchanged_with_insights_enabled(
    base: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    engine = InsightEngine(base.layer)
    original = eval_runner.EvalAnalyst
    monkeypatch.setattr(eval_runner, "EvalAnalyst", lambda **kw: original(**kw, insights=engine))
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
    judged = [r for r in records if r.get("insights", {}).get("outcomes")]
    assert len(judged) >= 4  # the explain_change cases that match a rule were judged
