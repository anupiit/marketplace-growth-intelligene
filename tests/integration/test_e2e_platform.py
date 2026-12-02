"""Phase 7G: the whole platform as one product, end to end, on POSTGRES_TEST_DB (synthetic data).

    generate (seeded) -> validate -> load -> transform -> KPI reference parity / quality / fan-out
    -> 59 approved templates as mgip_agent -> natural-language question through the REAL Streamlit
    analyst screen (7E graph, 7C service, 7B executor, 7D verification; fake LLM gateway only)
    -> every non-answer path -> failure recovery (database down, bad credentials, missing config,
    SQL policy rejection, LLM timeout / malformed output, audit write failure, UI startup failure).

No live LLM call is made; no API key is needed.
"""

from __future__ import annotations

import json
import re
from datetime import date
from pathlib import Path
from typing import Any

import pytest
from sqlalchemy import Engine, create_engine, text
from sqlalchemy.engine import URL
from streamlit.testing.v1 import AppTest

from mgip.agent.audit import AuditLog
from mgip.agent.errors import AgentError, ErrorCode
from mgip.agent.graph.workflow import Analyst, DatasetWindow
from mgip.agent.llm.base import LlmRequest
from mgip.agent.llm.errors import LlmError
from mgip.agent.llm.fake import FakeGateway
from mgip.agent.semantic.catalog import SemanticLayer, load_semantic_layer
from mgip.agent.semantic.service import TemplateResult, run_template
from mgip.agent.sql.executor import execute_validated
from mgip.agent.sql.guard import validate_sql
from mgip.agent.sql.policy import ValidatorPolicy, policy_from_database
from mgip.app.services.backend import AnalystBackend
from mgip.config.settings import get_settings
from mgip.pipeline.loader import load_run
from mgip.pipeline.quality import run_quality
from mgip.pipeline.transform import run_transform
from mgip.validation.validator import validate_run, write_report
from tests.fixtures.runs import make_run, read_manifest
from tests.integration.mart_helpers import kpi_mismatches
from tests.integration.semantic_checks import check_all

pytestmark = pytest.mark.integration
SEED, RUN_ID = 11, "e2e_s11"
SCREEN = """
import streamlit as st
from mgip.app.screens import {screen}
{screen}.render(st.session_state["backend"])
"""


# ------------------------------------------------------------------ fixtures
@pytest.fixture(scope="module")
def platform(
    app_engine: Engine, workspace: dict[str, Path], tmp_path_factory: pytest.TempPathFactory
) -> Engine:
    raw = tmp_path_factory.mktemp("e2e_raw")
    run = make_run(raw, RUN_ID, seed=SEED)
    result = validate_run(run)
    assert result.passed, [c.name for c in result.errors]
    write_report(result, workspace["processed"])  # the loader requires a passed report
    load_run(run, app_engine, workspace["processed"])
    transformed = run_transform(app_engine, raw)
    assert all(v == 0 for v in transformed.assertions.values()), transformed.assertions
    return app_engine


@pytest.fixture(scope="module")
def layer() -> SemanticLayer:
    return load_semantic_layer()


@pytest.fixture(scope="module")
def policy(platform: Engine, agent_engine: Engine) -> ValidatorPolicy:
    return policy_from_database(agent_engine)


def wiring(agent_engine: Engine, layer: SemanticLayer, policy: ValidatorPolicy):  # type: ignore[no-untyped-def]
    """The 7E runtime wiring, pointed at the TEST database (runtime.build_analyst targets the main DB)."""

    def runner(template_id: str, params: dict[str, Any]) -> TemplateResult:
        return run_template(template_id, params, engine=agent_engine, layer=layer, policy=policy)

    def dataset() -> DatasetWindow:
        q = validate_sql(
            "SELECT window_start_date, snapshot_date, is_synthetic FROM agent_dataset_info",
            policy,
            1,
        )
        start, end, synthetic = execute_validated(q, engine=agent_engine, max_rows=1).rows[0]
        return DatasetWindow(start.isoformat(), end.isoformat(), bool(synthetic))

    return runner, dataset


def backend(agent_engine: Engine, layer: SemanticLayer, policy: ValidatorPolicy, *, live: Any = None,
            audit: AuditLog | None = None, runner: Any = None) -> AnalystBackend:  # fmt: skip
    run, dataset = wiring(agent_engine, layer, policy)
    base = Analyst(
        layer=layer, gateway=FakeGateway(), runner=runner or run, dataset=dataset, audit=audit
    )
    return AnalystBackend(
        base, live_gateway_factory=(lambda: live) if live is not None else _no_llm
    )


def _no_llm() -> Any:
    from mgip.exceptions import ConfigError  # noqa: PLC0415

    raise ConfigError("ANTHROPIC_API_KEY is not set")


def narrator(req: LlmRequest) -> dict[str, Any]:
    data = json.loads(re.search(r"<data>(.*)</data>", req.user, re.S).group(1))  # type: ignore[union-attr]
    first = data["evidence"][0]["id"]
    return {"direct_answer": f"{{{{{first}.metric}}}}: {{{{{first}}}}}.", "findings": [],
            "caveat_ids": data["caveat_ids"]}  # fmt: skip


def ask_in_ui(b: AnalystBackend, question: str) -> AppTest:
    at = AppTest.from_string(SCREEN.format(screen="analyst"), default_timeout=120)
    at.session_state["backend"] = b
    at.run()
    at.text_area(key="free-question").input(question).run()
    at.button(key="free-submit").click().run()
    assert not at.exception, [e.value for e in at.exception]
    return at


def ui_text(at: AppTest) -> str:
    parts = [m.value for m in at.markdown] + [c.value for c in at.caption]
    parts += [x.value for x in (*at.info, *at.warning, *at.error, *at.success)]
    return "\n".join(str(p) for p in parts)


# ------------------------------------------------------------------ A. data pipeline
def test_generation_is_reproducible(tmp_path: Path) -> None:
    a = read_manifest(make_run(tmp_path / "a", RUN_ID, seed=SEED))
    b = read_manifest(make_run(tmp_path / "b", RUN_ID, seed=SEED))
    c = read_manifest(make_run(tmp_path / "c", RUN_ID, seed=SEED + 1))
    assert a["dataset_fingerprint"] == b["dataset_fingerprint"] != c["dataset_fingerprint"]
    assert a["row_counts"] == b["row_counts"]


def test_pipeline_kpis_match_the_phase4_reference_and_quality_passes(platform: Engine) -> None:
    assert kpi_mismatches(platform) == []
    q = run_quality(platform)
    assert q.passed, [r["name"] for r in q.failures]


@pytest.mark.parametrize(
    ("table", "key"),
    [
        ("mart.fct_orders", "order_id"),
        ("mart.seller_risk_rule_tiers", "seller_id, snapshot_date"),
        ("mart.agg_seller_monthly", "seller_id, month_start"),
        ("mart.agg_customer_cohorts", "cohort_month, months_since_first_order"),
        ("mart.agg_daily_kpis", "date_key"),
        ("mart.agent_sessions_monthly", "month_start, dimension, dimension_value"),
    ],
)
def test_no_duplicate_keys_in_marts(platform: Engine, table: str, key: str) -> None:
    with platform.connect() as conn:
        total, distinct = conn.execute(
            text(f"SELECT count(*), count(DISTINCT ({key})) FROM {table}")
        ).one()
    assert total == distinct and total > 0, table


# ------------------------------------------------------------------ B. analytics
def test_all_59_templates_reconcile_on_the_e2e_dataset(
    platform: Engine, agent_engine: Engine, layer: SemanticLayer, policy: ValidatorPolicy
) -> None:
    assert check_all(layer, platform, agent_engine, policy) == []


# ------------------------------------------------------------------ C. AI analyst through Streamlit
def test_natural_language_question_to_verified_answer_in_streamlit(
    platform: Engine,
    agent_engine: Engine,
    layer: SemanticLayer,
    policy: ValidatorPolicy,
    tmp_path: Path,
) -> None:
    live = FakeGateway({"intent": [{"intent": "kpi_value", "kpi": "gmv"}], "narrate": [narrator]})
    audit = AuditLog(tmp_path / "audit.jsonl")
    at = ask_in_ui(
        backend(agent_engine, layer, policy, live=live, audit=audit), "What is total GMV?"
    )
    with platform.connect() as conn:
        gmv = conn.execute(
            text("SELECT value FROM mart.v_kpi_summary WHERE kpi_id = 'gmv'")
        ).scalar_one()
    t = ui_text(at)
    assert "Answer (verified against the evidence)" in t
    assert (
        f"Gross Merchandise Value (GMV): ${gmv:,.2f}." in t
    )  # the LLM's placeholder wording, verified
    assert "Synthetic data." in t
    rec = json.loads((tmp_path / "audit.jsonl").read_text(encoding="utf-8").splitlines()[-1])
    assert rec["outcome"] == "answered" and rec["calls"][0]["template_id"] == "gmv.total"
    assert "What is total GMV" not in json.dumps(rec)
    assert [c.purpose for c in live.calls] == ["intent", "narrate"]


@pytest.mark.parametrize(
    ("proposal", "box", "fragment"),
    [
        ({"intent": "kpi_value", "kpi": "revenue"}, "info", "More detail needed"),
        ({"intent": "ranking", "kpi": "aov", "breakdown": "seller"}, "warning", "order-level KPI"),
        (
            {"intent": "kpi_value", "kpi": "gmv", "top_category": "space_travel"},
            "info",
            "not a value of zero",
        ),
        ({"intent": "unsupported"}, "warning", "outside the approved KPIs"),
    ],
)
def test_clarification_refusal_and_no_data_paths_in_streamlit(
    platform: Engine, agent_engine: Engine, layer: SemanticLayer, policy: ValidatorPolicy,
    proposal: dict[str, Any], box: str, fragment: str,
) -> None:  # fmt: skip
    at = ask_in_ui(
        backend(agent_engine, layer, policy, live=FakeGateway({"intent": [proposal]})), "question"
    )
    assert fragment in "\n".join(x.value for x in getattr(at, box))
    assert not at.expander or all(e.label != "Verification" for e in at.expander)


def test_suppressed_session_groups_are_never_shown_as_values(
    platform: Engine, agent_engine: Engine, layer: SemanticLayer, policy: ValidatorPolicy
) -> None:
    with platform.connect() as conn:
        groups = conn.execute(text(
            "SELECT dimension, bool_and(is_suppressed), bool_or(is_suppressed) FROM mart.agent_sessions_monthly "
            "GROUP BY 1 ORDER BY 1")).all()  # fmt: skip
    if not any(any_s for _, _, any_s in groups):
        pytest.skip("the e2e dataset has no suppressed session groups")
    dim = next(d for d, _, any_s in groups if any_s)
    all_suppressed = next(a for d, a, _ in groups if d == dim)
    proposal = {
        "intent": "ranking",
        "kpi": "cvr",
        "breakdown": "session_dimension",
        "session_dimension": dim,
    }
    b = backend(
        agent_engine,
        layer,
        policy,
        live=FakeGateway({"intent": [proposal], "narrate": [narrator] * 2}),
    )
    at = ask_in_ui(b, "conversion by dimension")
    t = ui_text(at)
    assert "suppressed" in t
    if all_suppressed:
        assert "No matching data" in t


# ------------------------------------------------------------------ E. failure recovery
def test_database_unavailable_and_bad_credentials_map_to_safe_errors(
    platform: Engine, policy: ValidatorPolicy
) -> None:
    s = get_settings()
    password = s.mgip_agent_password.get_secret_value()
    q = validate_sql("SELECT kpi_id FROM v_kpi_summary", policy, 5)
    for port, pw in ((1, password), (s.postgres_port, "wrong-password-for-e2e")):
        engine = create_engine(URL.create("postgresql+psycopg", username=s.mgip_agent_user, password=pw,
                                          host=s.postgres_host, port=port, database=s.postgres_test_db),
                               connect_args={"connect_timeout": 3})  # fmt: skip
        with pytest.raises(AgentError) as info:
            execute_validated(q, engine=engine, max_rows=5)
        assert info.value.code is ErrorCode.E_DB_OTHER
        assert password not in str(info.value) and "wrong-password" not in info.value.user_message
        engine.dispose()


def test_sql_policy_rejection_is_an_error_not_an_answer(
    platform: Engine, agent_engine: Engine, layer: SemanticLayer, policy: ValidatorPolicy
) -> None:
    def forged(template_id: str, params: dict[str, Any]) -> TemplateResult:
        validate_sql("SELECT * FROM core.orders", policy, 10)  # raises SqlRejected (R11/R12)
        raise AssertionError("unreachable")

    b = backend(agent_engine, layer, policy, live=FakeGateway({"intent": [{"intent": "kpi_value", "kpi": "gmv"}]}),
                runner=forged)  # fmt: skip
    at = ask_in_ui(b, "GMV?")
    assert "No answer was produced" in "\n".join(e.value for e in at.error)
    assert "core.orders" not in ui_text(at)


@pytest.mark.parametrize(
    "intent_script",
    [[LlmError(ErrorCode.E_LLM_TIMEOUT)] * 3, [{"intent": "sql", "query": "DROP TABLE x"}] * 2],
    ids=["llm-timeout", "malformed-output"],
)
def test_llm_failures_are_errors_not_answers(
    platform: Engine,
    agent_engine: Engine,
    layer: SemanticLayer,
    policy: ValidatorPolicy,
    intent_script: list[Any],
) -> None:
    at = ask_in_ui(
        backend(agent_engine, layer, policy, live=FakeGateway({"intent": intent_script})), "GMV?"
    )
    assert "No answer was produced" in "\n".join(e.value for e in at.error)
    assert not re.search(r"\$\d", ui_text(at))  # no figure is shown


def test_audit_write_failure_is_reported_and_does_not_change_the_answer(
    platform: Engine,
    agent_engine: Engine,
    layer: SemanticLayer,
    policy: ValidatorPolicy,
    tmp_path: Path,
) -> None:
    live = FakeGateway({"intent": [{"intent": "kpi_value", "kpi": "gmv"}], "narrate": [narrator]})
    b = backend(
        agent_engine, layer, policy, live=live, audit=AuditLog(tmp_path)
    )  # a directory: write fails
    at = ask_in_ui(b, "GMV?")
    t = ui_text(at)
    assert "Answer (verified against the evidence)" in t and "Audit logged: no" in t


STARTUP = """
import runpy
import mgip.app.state as state
def broken():
    raise {exc}
state._shared_backend = broken
runpy.run_path(r"{main}", run_name="__main__")
"""


@pytest.mark.parametrize(
    "exc",
    [
        'ConnectionRefusedError("connection to server at 127.0.0.1 port 5433 failed: password=hunter2")',
        '__import__("mgip.exceptions").exceptions.ConfigError("MGIP_AGENT_PASSWORD is missing")',
        '__import__("sqlalchemy.exc").exc.OperationalError("SELECT 1", {}, Exception("postgresql://u:hunter2@h"))',
    ],
    ids=["db-down", "missing-config", "bad-credentials"],
)
def test_streamlit_startup_failures_show_a_safe_message(exc: str) -> None:
    main = Path(__file__).resolve().parents[2] / "src" / "mgip" / "app" / "main.py"
    at = AppTest.from_string(
        STARTUP.format(exc=exc, main=str(main).replace("\\", "/")), default_timeout=60
    )
    at.run()
    assert not at.exception  # no traceback reaches the browser
    msg = "\n".join(e.value for e in at.error)
    assert "analytics backend is unavailable" in msg
    assert "hunter2" not in ui_text(at) and "postgresql://" not in ui_text(at)


def test_dataset_window_is_the_e2e_run(platform: Engine, agent_engine: Engine, layer: SemanticLayer,
                                       policy: ValidatorPolicy) -> None:  # fmt: skip
    _, dataset = wiring(agent_engine, layer, policy)
    w = dataset()
    assert w.is_synthetic and date.fromisoformat(w.window_start) < date.fromisoformat(w.data_end)
