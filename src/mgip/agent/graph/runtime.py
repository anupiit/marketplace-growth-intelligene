"""Default wiring of the analyst (Phase 7E): the ONLY place the graph meets the database.

* ``runner``: Phase 7C ``run_template`` as ``mgip_agent`` (Phase 7B validator, read-only executor,
  row and byte caps, timeout). It is called only with template ids from the approved registry.
* ``dataset``: the dataset window from ``mart.agent_dataset_info`` through the same validator and
  executor.
* ``gateway``: the configured provider (``LLM_PROVIDER``: anthropic or gemini, see
  ``mgip.agent.llm.PROVIDERS``). Credentials are read lazily from Settings; no key is needed until a
  question is actually asked.
"""

from __future__ import annotations

from datetime import date
from typing import Any

from mgip.agent.audit import AuditLog
from mgip.agent.errors import AgentError, ErrorCode
from mgip.agent.graph.workflow import Analyst, DatasetWindow
from mgip.agent.intel.engine import InsightEngine
from mgip.agent.intel.followups import FollowUpGenerator
from mgip.agent.llm import get_gateway
from mgip.agent.llm.base import LlmGateway
from mgip.agent.semantic.catalog import get_semantic_layer
from mgip.agent.semantic.service import TemplateResult, run_template
from mgip.agent.sql.executor import execute_validated
from mgip.agent.sql.guard import validate_sql
from mgip.agent.sql.policy import policy_from_database
from mgip.config.settings import get_settings
from mgip.db.engine import get_engine

WINDOW_SQL = "SELECT window_start_date, snapshot_date, is_synthetic FROM agent_dataset_info"


def build_analyst(gateway: LlmGateway | None = None, audit: AuditLog | None = None) -> Analyst:
    layer = get_semantic_layer()
    engine = get_engine("agent")
    policy = policy_from_database(engine)

    def runner(template_id: str, params: dict[str, Any]) -> TemplateResult:
        return run_template(template_id, params, engine=engine, layer=layer, policy=policy)

    def dataset() -> DatasetWindow:
        res = execute_validated(
            validate_sql(WINDOW_SQL, policy, max_rows=1), engine=engine, max_rows=1
        )
        if res.row_count != 1:
            raise AgentError(ErrorCode.E_DB_OTHER, "dataset context unavailable")
        start, end, synthetic = res.rows[0]
        if not isinstance(start, date) or not isinstance(end, date):
            raise AgentError(ErrorCode.E_DB_OTHER, "dataset context malformed")
        return DatasetWindow(start.isoformat(), end.isoformat(), bool(synthetic))

    enabled = get_settings().analyst_insights  # Phase 9B/9D switch, off by default
    return Analyst(
        layer=layer,
        gateway=gateway or get_gateway(),
        runner=runner,
        dataset=dataset,
        audit=audit if audit is not None else AuditLog(),
        insights=InsightEngine(layer) if enabled else None,
        followups=FollowUpGenerator(layer) if enabled else None,
    )
