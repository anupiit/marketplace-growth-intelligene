"""Phase 7F screens rendered headlessly with Streamlit's AppTest over the offline fake backend."""

from __future__ import annotations

from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

from mgip.app.state import LAST_RESPONSE
from tests.unit.app.fakes import fake_backend

SCREENS = ("overview", "analyst", "kpi_explorer", "customers", "sellers", "operations")
MAIN = Path(__file__).resolve().parents[3] / "src" / "mgip" / "app" / "main.py"
SECRET = "postgresql://mgip_agent:hunter2@db:5432/marketplace"

SCRIPT = """
import streamlit as st
from mgip.agent.errors import AgentError, ErrorCode
from tests.unit.app.fakes import FakeRunner, failing_backend, fake_backend
from mgip.app.screens import {screen}
if "backend" not in st.session_state:
    st.session_state["backend"] = {factory}
{screen}.render(st.session_state["backend"])
"""


def app(screen: str, factory: str = "fake_backend()") -> AppTest:
    at = AppTest.from_string(SCRIPT.format(screen=screen, factory=factory), default_timeout=60)
    at.run()
    assert not at.exception, [e.value for e in at.exception]
    return at


def texts(at: AppTest) -> str:
    parts = (
        [m.value for m in at.markdown] + [c.value for c in at.caption] + [x.value for x in at.info]
    )
    parts += (
        [w.value for w in at.warning]
        + [e.value for e in at.error]
        + [s.value for s in at.subheader]
    )
    return "\n".join(str(p) for p in parts)


@pytest.mark.parametrize("screen", SCREENS)
def test_every_screen_renders_with_the_synthetic_disclaimer(screen: str) -> None:
    at = app(screen)
    assert "Synthetic data." in texts(at) and "describes no real marketplace" in texts(at)
    assert not at.error


def test_full_app_starts_with_navigation_and_sidebar_notice() -> None:
    at = AppTest.from_file(str(MAIN), default_timeout=60)
    at.session_state["backend"] = fake_backend()
    at.run()
    assert not at.exception, [e.value for e in at.exception]
    assert "All data is synthetic" in "\n".join(c.value for c in at.sidebar.caption)
    assert len(at.metric) == 8  # the default page is the Executive Overview


def test_overview_cards_show_7d_formatted_values() -> None:
    at = app("overview")
    labels = [m.label for m in at.metric]
    assert labels[0] == "Gross Merchandise Value (GMV)" and len(labels) == 8
    assert at.metric[0].value == "$100.00" and at.metric[3].value.endswith("%")


# ------------------------------------------------------------------ AI analyst
def test_guided_question_renders_a_verified_answer_with_evidence() -> None:
    at = app("analyst")
    at.button(key="g-submit").click().run()
    assert not at.exception
    t = texts(at)
    assert "Answer (verified against the evidence)" in t
    assert "Gross Merchandise Value (GMV)" in t and "$100.00" in t
    assert "offline guided mode" in t  # the deterministic wording is disclosed
    labels = [e.label for e in at.expander]
    assert any(x.startswith("Evidence (1 item)") for x in labels)
    assert {"Metric definitions used", "Verification", "Limitations and caveats"} <= set(labels)
    resp = at.session_state[LAST_RESPONSE]
    assert resp.outcome == "answered" and resp.answer.verification.ok


def test_guided_explain_change_and_ranking_routes() -> None:
    at = app("analyst")
    at.selectbox(key="g-intent").set_value("Where did it change? (explain change)").run()
    at.selectbox(key="g-kpi").set_value("On-Time Delivery Rate (Delivery SLA)").run()
    at.selectbox(key="g-dim").set_value("carrier").run()
    at.button(key="g-submit").click().run()
    assert not at.exception and at.session_state[LAST_RESPONSE].outcome == "answered"
    assert "accounted for" in texts(at)
    at.selectbox(key="g-intent").set_value("Ranking (top / bottom)").run()
    at.selectbox(key="g-kpi").set_value("Average Order Value (AOV)").run()
    assert "has no approved breakdown dimension" in texts(at)  # unsupported is never offered


def test_plain_english_is_disabled_without_a_model() -> None:
    at = app("analyst")
    assert "ANTHROPIC_API_KEY" in texts(at)
    assert at.button(key="free-submit").disabled


SCRIPT_RESPONSE = """
import streamlit as st
from mgip.agent.graph.workflow import AgentResponse
from mgip.app.components.answer import render_response
render_response(AgentResponse(request_id="r1", outcome="{outcome}", message="{message}", code="X"), "DISCLAIMER TEXT")
"""


@pytest.mark.parametrize(
    ("outcome", "kind", "label"),
    [
        ("clarification", "info", "More detail needed"),
        ("refused", "warning", "Not supported"),
        ("no_data", "info", "No matching data"),
        ("error", "error", "No answer was produced"),
    ],
)
def test_each_non_answer_outcome_is_clearly_distinguished(
    outcome: str, kind: str, label: str
) -> None:
    at = AppTest.from_string(
        SCRIPT_RESPONSE.format(outcome=outcome, message="Detail for the user.")
    )
    at.run()
    assert not at.exception
    box = getattr(at, kind)
    assert len(box) == 1 and label in box[0].value and "Detail for the user." in box[0].value
    assert "DISCLAIMER TEXT" in "\n".join(m.value for m in at.markdown)
    assert not at.expander  # no evidence or definitions without a verified answer


# ------------------------------------------------------------------ KPI explorer
def test_kpi_explorer_search_definitions_and_supported_queries() -> None:
    at = app("kpi_explorer")
    assert len(at.selectbox(key="kx-kpi").options) == 17
    at.text_input(key="kx-search").input("sla").run()
    assert at.selectbox(key="kx-kpi").options == ["On-Time Delivery Rate (Delivery SLA)"]
    at.text_input(key="kx-search").input("aov").run()
    t = texts(at)
    assert "SUM(line_total of non-cancelled orders)" in t
    assert any(e.label == "Not supported (and why)" for e in at.expander)
    breakdowns = at.selectbox(key="kx-b-aov").options
    assert set(breakdowns) == {"total", "month"}  # only approved templates are offered
    at.button(key="kx-run-aov.total").click().run()
    assert not at.exception and at.dataframe
    at.text_input(key="kx-search").input("zzz").run()
    assert "No approved KPI matches" in texts(at)


# ------------------------------------------------------------------ errors and untrusted data
def test_backend_failures_show_only_the_safe_message() -> None:
    at = app("overview", f'failing_backend(AgentError(ErrorCode.E_DB_OTHER, "{SECRET}"))')
    t = texts(at)
    assert "The database could not run the query." in t
    assert "hunter2" not in t and "postgresql://" not in t


def test_parameter_errors_explain_the_validation_problem() -> None:
    factory = 'failing_backend(AgentError(ErrorCode.E_TEMPLATE_PARAM, "period_start is after the data end"))'
    at = app("kpi_explorer", factory)
    at.button(key="kx-run-gmv.total").click().run()
    assert "period_start is after the data end" in texts(at)


def test_hostile_database_text_is_never_rendered_as_html() -> None:
    at = app(
        "sellers", "fake_backend(FakeRunner(seller_name='<script>alert(1)</script> {{{{ev_x}}}}'))"
    )
    html_blocks = [m.value for m in at.markdown if m.allow_html]
    assert not any("<script" in v for v in html_blocks)
    assert any("<script>" in str(m.value) for m in at.metric)  # shown as plain text only


def test_only_the_last_response_is_kept_in_session_state() -> None:
    at = app("analyst")
    at.button(key="g-submit").click().run()
    first = at.session_state[LAST_RESPONSE].request_id
    at.button(key="g-submit").click().run()
    assert at.session_state[LAST_RESPONSE].request_id != first
    for k in ("history", "chat_history", "messages", "conversation", "api_key", "password"):
        assert k not in at.session_state  # no conversation memory, no credentials
