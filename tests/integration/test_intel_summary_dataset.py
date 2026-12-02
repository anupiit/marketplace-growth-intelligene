"""Phase 9E on the MAIN database (FULL, synthetic): the business performance summary through the
production runner (7C templates as mgip_agent behind the 7B validator) and the backend's cache.
Values are checked against an independent owner-role aggregate. No language model, no API key.

    pytest -m dataset tests/integration/test_intel_summary_dataset.py
"""

from __future__ import annotations

from datetime import date
from typing import Any

import pytest
from sqlalchemy import text

from mgip.agent.audit import AuditLog
from mgip.agent.graph.intent import Plan, resolve
from mgip.agent.graph.runtime import build_analyst
from mgip.agent.graph.workflow import Analyst
from mgip.agent.intel.engine import InsightEngine
from mgip.agent.intel.followups import FollowUpGenerator
from mgip.agent.intel.summary import SummaryPeriodError, summary_pair
from mgip.agent.llm.fake import FakeGateway
from mgip.agent.verify import CAUSAL
from mgip.app.services.backend import AnalystBackend
from mgip.db.engine import get_engine

pytestmark = pytest.mark.dataset
Y2025 = summary_pair(date(2025, 1, 1), date(2025, 12, 31))
Q3 = summary_pair(date(2025, 7, 1), date(2025, 9, 30))


@pytest.fixture(scope="module")
def backend(tmp_path_factory: pytest.TempPathFactory) -> AnalystBackend:
    with get_engine("app").connect() as conn:
        if (
            conn.execute(text("SELECT to_regclass('mart.agent_sessions_monthly')")).scalar_one()
            is None
        ):
            pytest.skip("mart not built in the main database (run `mgip transform`)")
    tmp = tmp_path_factory.mktemp("summary")
    base = build_analyst(gateway=FakeGateway({}), audit=AuditLog(tmp / "unused.jsonl"))
    enabled = Analyst(layer=base.layer, gateway=base.gateway, runner=base.runner,
                      dataset=base.dataset, audit=None, insights=InsightEngine(base.layer),
                      followups=FollowUpGenerator(base.layer))  # fmt: skip
    return AnalystBackend(enabled, live_gateway_factory=lambda: None)


@pytest.fixture(scope="module")
def y2025(backend: AnalystBackend) -> Any:
    return backend.summary(Y2025)


def test_every_section_is_built_and_every_value_is_verified(y2025: Any) -> None:
    assert [s.spec.id for s in y2025.sections] == ["revenue", "customers", "sellers", "funnel",
                                                   "operations", "delivery"]  # fmt: skip
    assert y2025.failures == 0 and y2025.comparison_available
    for sec in y2025.sections:
        assert sec.status in ("complete", "partial"), sec.spec.id
        for x in sec.lines:
            if x.answer is not None:
                assert x.answer.verification.ok, x.kpi
        for b in sec.breakdowns:
            assert b.status == "ok" and b.answer.verification.ok, b.title
    lines = {x.kpi: x for sec in y2025.sections for x in sec.lines}
    # recent cohorts: censored, shown as not measurable (never zero)
    assert lines["customer_nmv_12m"].status == "not_measurable"
    assert all(x.status == "compared" for k, x in lines.items() if k != "customer_nmv_12m")


def test_values_equal_an_independent_owner_role_aggregate(y2025: Any) -> None:
    lines = {x.kpi: x for sec in y2025.sections for x in sec.lines}
    with get_engine("app").connect() as conn:
        row = conn.execute(text(
            "SELECT sum(gmv) FILTER (WHERE date_key BETWEEN '2025-01-01' AND '2025-12-31'), "
            "sum(gmv) FILTER (WHERE date_key BETWEEN '2024-01-01' AND '2024-12-31'), "
            "sum(orders_placed) FILTER (WHERE date_key BETWEEN '2025-01-01' AND '2025-12-31'), "
            "sum(orders_placed) FILTER (WHERE date_key BETWEEN '2024-01-01' AND '2024-12-31') "
            "FROM mart.agg_daily_kpis")).one()  # fmt: skip
    for kpi, cur, prev in (("gmv", row[0], row[1]), ("order_count", row[2], row[3])):
        x = lines[kpi]
        assert x.ev(x.current_id).value == cur and x.ev(x.previous_id).value == prev, kpi
        assert x.ev(x.change_id).value == cur - prev, kpi


def test_quarter_summary_places_the_i04_insight_and_its_diagnosis_in_delivery(
    backend: AnalystBackend,
) -> None:
    s = backend.summary(Q3)
    delivery = next(x for x in s.sections if x.spec.id == "delivery")
    (ins,) = [i for i in delivery.insights if i.rule_id == "I04"]
    assert ins.diagnosis is not None and ins.diagnosis.decomposed
    assert ins.verification.ok and ins.diagnosis.verification.ok
    placed = [i.id for sec in s.sections for i in sec.insights]
    assert len(placed) == len(set(placed))
    assert any(text.startswith("Insight: On-time delivery") for _, text in s.executive)


def test_follow_ups_execute_through_the_guided_analyst(backend: AnalystBackend) -> None:
    s = backend.summary(Q3)
    seen: set[str] = set()
    for sec in s.sections:
        for f in sec.follow_ups:
            assert isinstance(resolve(f.proposal, backend.layer), Plan)
            assert f.plan_id not in seen and not CAUSAL.search(f.question)
            seen.add(f.plan_id)
            resp = backend.ask_guided(f.proposal, origin=f"follow_up:{f.id}")
            assert resp.outcome == "answered", (f.question, resp.message)
            assert resp.answer is not None and resp.answer.verification.ok
    assert seen


def test_cache_reuse_and_periods(backend: AnalystBackend) -> None:
    first = backend.summary(Y2025)  # the module fixture already ran it: warm
    assert first.queries == first.template_calls - first.cache_hits
    none = backend.summary(summary_pair(date(2023, 1, 1), date(2023, 12, 31)))
    assert not none.comparison_available and none.insight_report is None
    assert all(x.change_id is None for sec in none.sections for x in sec.lines)
    w = backend.window()
    end = date.fromisoformat(w.data_end)
    with pytest.raises(SummaryPeriodError, match="incomplete"):
        backend.summary(summary_pair(date(end.year, 1, 1), date(end.year, 12, 31)))
