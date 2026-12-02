"""Phase 7C on the MAIN database (FULL or DEV, whichever is loaded): every approved KPI template runs
as mgip_agent and reconciles exactly with the approved views. Run after `mgip transform`:

    pytest -m dataset tests/integration/test_agent_semantic_dataset.py
"""

from __future__ import annotations

import pytest
from sqlalchemy import Engine, text

from mgip.agent.semantic.catalog import load_semantic_layer
from mgip.agent.semantic.service import run_kpi_query
from mgip.agent.sql.policy import policy_from_database
from mgip.db.engine import get_engine
from tests.integration.semantic_checks import check_all

pytestmark = pytest.mark.dataset


@pytest.fixture(scope="module")
def engines() -> tuple[Engine, Engine]:
    app = get_engine("app")
    with app.connect() as conn:
        if (
            conn.execute(text("SELECT to_regclass('mart.agent_sessions_monthly')")).scalar_one()
            is None
        ):
            pytest.skip(
                "Phase 7C mart objects not built in the main database (run `mgip transform`)"
            )
    return app, get_engine("agent")


def test_every_template_reconciles_on_the_main_dataset(engines: tuple[Engine, Engine]) -> None:
    app, agent = engines
    assert check_all(load_semantic_layer(), app, agent, policy_from_database(agent)) == []


def test_session_view_is_complete_and_unsuppressed_on_the_main_dataset(
    engines: tuple[Engine, Engine],
) -> None:
    app, agent = engines
    with app.connect() as conn:
        suppressed, smallest = conn.execute(
            text(
                "SELECT count(*) FILTER (WHERE is_suppressed), min(sessions) "
                "FROM mart.agent_sessions_monthly"
            )
        ).one()
    assert suppressed == 0 and smallest >= 10
    res = run_kpi_query(
        "session_conversion_rate", "session_dimension", {"dimension": "device_type"}, engine=agent
    )
    assert {r["dimension_value"] for r in res.records()} >= {"desktop", "mobile"}
    assert res.metadata["dataset"]["is_synthetic"] is True
