"""Phase 9C on the MAIN database (FULL, synthetic): root-cause exploration through the production
runner, rules version 2 (P1, P2), and reproducibility of rules version 1. No LLM, no API key.

    pytest -m dataset tests/integration/test_intel_diagnose_dataset.py
"""

from __future__ import annotations

from datetime import date
from decimal import Decimal
from typing import Any

import pytest
from sqlalchemy import text

from mgip.agent.audit import AuditLog
from mgip.agent.compose import EXACT
from mgip.agent.graph.runtime import build_analyst
from mgip.agent.intel.config import V1_RULES_PATH, load_insight_config
from mgip.agent.intel.diagnose import SUPPORTED_KPIS, Diagnoser
from mgip.agent.intel.engine import InsightEngine
from mgip.agent.intel.execution import CachedRunner
from mgip.agent.intel.model import PeriodPair
from mgip.agent.llm.fake import FakeGateway
from mgip.db.engine import get_engine

pytestmark = pytest.mark.dataset
Q3 = PeriodPair.year_on_year(date(2025, 7, 1), date(2025, 9, 30))
DEC = PeriodPair.year_on_year(date(2025, 12, 1), date(2025, 12, 31))
MAR = PeriodPair.year_on_year(date(2024, 3, 1), date(2024, 3, 31))


@pytest.fixture(scope="module")
def base(tmp_path_factory: pytest.TempPathFactory) -> Any:
    with get_engine("app").connect() as conn:
        if (
            conn.execute(text("SELECT to_regclass('mart.agent_sessions_monthly')")).scalar_one()
            is None
        ):
            pytest.skip("mart not built in the main database (run `mgip transform`)")
    tmp = tmp_path_factory.mktemp("diag")
    return build_analyst(gateway=FakeGateway({}), audit=AuditLog(tmp / "unused.jsonl"))


@pytest.fixture(scope="module")
def reports(base: Any) -> dict[str, Any]:
    run = CachedRunner(base.runner, base.layer.templates)
    return {k: Diagnoser(base.layer).diagnose(k, Q3, run, require_material=False)
            for k in SUPPORTED_KPIS}  # fmt: skip


def test_all_twelve_kpis_decompose_verify_and_reconcile(reports: dict[str, Any]) -> None:
    for kpi, r in reports.items():
        assert r.status == "diagnosed" and r.decomposed, kpi
        assert r.verification is not None and r.verification.ok, kpi
        for d in r.decomposed:
            assert d.verification is not None and d.verification.ok, (kpi, d.label)
            assert abs(Decimal(d.reconciliation_difference)) <= EXACT, (kpi, d.label)
            parts = [r.bundle.items[c.change_id].value for c in d.positives + d.negatives]
            if d.residual_id:
                parts.append(r.bundle.items[d.residual_id].value)
            total = r.bundle.items[d.total_change_id].value
            assert abs(sum(parts, Decimal(0)) - total) <= EXACT, (kpi, d.label)
        assert {x.label for x in r.dimensions if x.status == "not_decomposable"} <= {"seller"}


def test_category_contributions_equal_an_independent_owner_role_oracle(
    reports: dict[str, Any],
) -> None:
    r = reports["gmv"]
    d = next(x for x in r.dimensions if x.label == "product category")
    got = {r.bundle.items[c.change_id].subject_label: r.bundle.items[c.change_id].value
           for c in d.positives + d.negatives}  # fmt: skip
    with get_engine("app").connect() as conn:
        rows = conn.execute(text(
            "SELECT p.top_category_name, "
            "sum(i.gross_value) FILTER (WHERE i.order_date BETWEEN '2025-07-01' AND '2025-09-30') "
            "- sum(i.gross_value) FILTER (WHERE i.order_date BETWEEN '2024-07-01' AND '2024-09-30') "
            "FROM mart.fct_order_items i JOIN mart.dim_product p USING (product_id) "
            "GROUP BY 1")).all()  # fmt: skip
    oracle = {name: value for name, value in rows if value != 0}
    assert got == oracle


def test_rules_v2_on_full_data_p1_and_p2(base: Any) -> None:
    v2 = InsightEngine(base.layer)
    dec = v2.run(DEC, base.runner, ("I01",))
    assert dec.outcomes[0].status == "not_fired"  # NMV/GMV ratio +4.97 %, below 5 %
    mar = v2.run(MAR, base.runner, ("I04", "I05"))
    assert [o.status for o in mar.outcomes] == ["not_applicable", "not_applicable"]
    q3 = v2.run(Q3, base.runner, ("I04",), diagnose=True)
    (ins,) = q3.insights
    assert "carrier_d" in ins.segments and ins.diagnosis is not None
    assert ins.diagnosis.kpi == "on_time_delivery_rate"
    assert {d.label for d in ins.diagnosis.decomposed} == {"carrier", "shipping method"}


def test_rules_v1_is_still_reproducible_on_full_data(base: Any) -> None:
    v1 = InsightEngine(base.layer, load_insight_config(V1_RULES_PATH))
    assert v1.run(DEC, base.runner, ("I01",)).outcomes[0].status == "fired"  # gap -7.94 pp
    assert v1.run(MAR, base.runner, ("I04",)).outcomes[0].status == "fired"  # monthly in v1


def test_an_immaterial_headline_runs_only_the_headline_queries(base: Any) -> None:
    run = CachedRunner(base.runner, base.layer.templates)
    r = Diagnoser(base.layer).diagnose("take_rate", Q3, run)
    assert r.status == "no_material_change" and run.calls == 2 and r.dimensions == []
