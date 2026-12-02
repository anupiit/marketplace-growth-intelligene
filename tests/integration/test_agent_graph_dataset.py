"""Phase 7E on the MAIN database (FULL): the LangGraph workflow end to end with the REAL Phase 7C
service (mgip_agent through the 7B executor) and a scripted FakeGateway (no LLM call, no API cost).

    pytest -m dataset tests/integration/test_agent_graph_dataset.py
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import pytest
from sqlalchemy import text

from mgip.agent.audit import AuditLog
from mgip.agent.graph.runtime import build_analyst
from mgip.agent.llm.base import LlmRequest
from mgip.agent.llm.fake import FakeGateway
from mgip.db.engine import get_engine

pytestmark = pytest.mark.dataset
Y25 = {"start": "2025-01-01", "end": "2025-12-31"}
Y24 = {"start": "2024-01-01", "end": "2024-12-31"}


@pytest.fixture(scope="module", autouse=True)
def built() -> None:
    with get_engine("app").connect() as conn:
        if (
            conn.execute(text("SELECT to_regclass('mart.agent_sessions_monthly')")).scalar_one()
            is None
        ):
            pytest.skip("mart not built in the main database (run `mgip transform`)")


def narrator(req: LlmRequest) -> dict[str, Any]:
    data = json.loads(re.search(r"<data>(.*)</data>", req.user, re.S).group(1))  # type: ignore[union-attr]
    first = data["evidence"][0]["id"]
    return {"direct_answer": f"{{{{{first}.metric}}}}: {{{{{first}}}}}.", "findings": [],
            "caveat_ids": data["caveat_ids"]}  # fmt: skip


def ask(tmp_path: Path, proposal: dict[str, Any], question: str = "q") -> Any:
    gw = FakeGateway({"intent": [proposal], "narrate": [narrator, narrator]})
    return build_analyst(gw, AuditLog(tmp_path / "audit.jsonl")).ask(question, "detailed")


def test_value_answer_matches_the_approved_aggregate(tmp_path: Path) -> None:
    r = ask(tmp_path, {"intent": "kpi_value", "kpi": "gmv", "period": Y25}, "What was GMV in 2025?")
    with get_engine("app").connect() as conn:
        oracle = conn.execute(text("SELECT sum(gmv) FROM mart.agg_daily_kpis "
                                   "WHERE date_key BETWEEN '2025-01-01' AND '2025-12-31'")).scalar_one()  # fmt: skip
    assert r.outcome == "answered" and r.answer.verification.ok and not r.used_fallback
    assert r.answer.direct_answer == f"Gross Merchandise Value (GMV): ${oracle:,.2f}."
    rec = json.loads((tmp_path / "audit.jsonl").read_text(encoding="utf-8").splitlines()[-1])
    assert rec["calls"][0]["template_id"] == "gmv.total" and rec["rows"] == {"main": 1}


@pytest.mark.parametrize(
    "proposal",
    [
        {"intent": "compare_periods", "kpi": "take rate", "period": Y25, "comparison_period": Y24},
        {"intent": "trend", "kpi": "cancellation rate", "grain": "quarter"},
        {"intent": "ranking", "kpi": "return rate", "breakdown": "seller", "n": 5},
        {"intent": "contribution", "kpi": "nmv", "breakdown": "seller", "period": Y25},
        {"intent": "explain_change", "kpi": "on-time delivery rate", "breakdown": "carrier",
         "period": Y25, "comparison_period": Y24},
        {"intent": "explain_change", "kpi": "net revenue", "breakdown": "seller", "period": Y25,
         "comparison_period": Y24},
        {"intent": "ranking", "kpi": "conversion rate", "breakdown": "session_dimension",
         "session_dimension": "device_type"},
        {"intent": "kpi_value", "kpi": "seller defect rate"},
        {"intent": "kpi_definition", "kpi": "customer_nmv_12m"},
    ],
)  # fmt: skip
def test_intents_answer_with_verified_evidence_on_full(
    tmp_path: Path, proposal: dict[str, Any]
) -> None:
    r = ask(tmp_path, proposal)
    assert r.outcome == "answered", (r.code, r.message)
    assert r.answer.verification.ok and r.answer.disclaimer.startswith("All MGIP data is synthetic")


def test_no_data_refusal_and_clarification_on_full(tmp_path: Path) -> None:
    assert (
        ask(tmp_path, {"intent": "kpi_value", "kpi": "gmv", "top_category": "space_travel"}).outcome
        == "no_data"
    )
    out = ask(
        tmp_path,
        {
            "intent": "kpi_value",
            "kpi": "gmv",
            "period": {"start": "2090-01-01", "end": "2090-12-31"},
        },
    )
    assert out.outcome == "refused" and "data end" in out.message
    assert (
        ask(tmp_path, {"intent": "ranking", "kpi": "aov", "breakdown": "seller"}).outcome
        == "refused"
    )
    assert ask(tmp_path, {"intent": "kpi_value", "kpi": "sales"}).outcome == "clarification"
