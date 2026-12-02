"""Phase 9E UI and backend: the summary screen exists only behind ANALYST_INSIGHTS, runs on demand
through Backend.run (shared cache), discloses synthetic data and runs chosen follow-ups through
the guided analyst. Headless Streamlit over the offline fake backend; no database, no LLM."""

from __future__ import annotations

from datetime import date
from pathlib import Path

from streamlit.testing.v1 import AppTest

from mgip.agent.intel.summary import summary_pair
from mgip.app.screens.summary import SUMMARY, SUMMARY_ANSWER, complete_periods
from mgip.config.settings import Settings
from tests.unit.app.fakes import fake_backend

MAIN = Path(__file__).resolve().parents[3] / "src" / "mgip" / "app" / "main.py"
SCRIPT = """
import streamlit as st
from tests.unit.app.fakes import fake_backend
from mgip.app.screens import summary
if "backend" not in st.session_state:
    st.session_state["backend"] = fake_backend(followups=True, insights={enabled})
summary.render(st.session_state["backend"])
"""


def screen(enabled: bool) -> AppTest:
    at = AppTest.from_string(SCRIPT.format(enabled=enabled), default_timeout=120)
    at.run()
    assert not at.exception, [e.value for e in at.exception]
    return at


def text(at: AppTest) -> str:
    parts = [m.value for m in at.markdown] + [c.value for c in at.caption]
    parts += [i.value for i in at.info] + [w.value for w in at.warning]
    return "\n".join(str(p) for p in parts)


def test_the_switch_is_off_by_default_and_the_screen_says_so() -> None:
    assert Settings.model_fields["analyst_insights"].default is False
    assert fake_backend().insights_enabled() is False
    at = screen(False)
    assert "The summary is disabled" in text(at) and "Synthetic data." in text(at)
    assert not [b for b in at.button if b.key == "s-build"]


def test_the_app_lists_the_summary_page_only_when_enabled() -> None:
    src = MAIN.read_text(encoding="utf-8")
    assert "if backend.insights_enabled():" in src and 'url_path="summary"' in src
    for enabled in (False, True):
        at = AppTest.from_file(str(MAIN), default_timeout=120)
        at.session_state["backend"] = fake_backend(insights=enabled)
        at.run()
        assert not at.exception, [e.value for e in at.exception]
        assert len(at.metric) == 8


def test_the_summary_is_built_on_demand_and_shows_every_section() -> None:
    at = screen(True)
    assert SUMMARY not in at.session_state  # nothing runs before the button (on demand)
    at.button(key="s-build").click().run()
    assert not at.exception, [e.value for e in at.exception]
    s = at.session_state[SUMMARY]
    t = text(at)
    for sec in s.sections:
        assert f"### {sec.spec.title}" in t
    assert "Executive summary" in t and t.count("Synthetic data.") >= 2
    assert (
        "Current period 2025-01-01 to 2025-12-31; comparison period 2024-01-01 to 2024-12-31" in t
    )
    assert "Not available: Unique buyers and active customers" in t
    assert len(at.metric) == sum(len(sec.lines) for sec in s.sections)


def test_a_suggested_question_runs_through_the_guided_analyst() -> None:
    at = screen(True)
    at.button(key="s-build").click().run()
    s = at.session_state[SUMMARY]
    first = next(f for sec in s.sections for f in sec.follow_ups)
    at.button(key=f"s-fu-{first.id}").click().run()
    assert not at.exception, [e.value for e in at.exception]
    resp = at.session_state[SUMMARY_ANSWER]
    assert resp.outcome == "answered" and resp.answer.verification.ok
    assert "Answer to the chosen question" in text(at)


def test_only_complete_calendar_periods_are_offered() -> None:
    full = complete_periods(date(2023, 1, 1), date(2026, 1, 1))
    assert [x[0] for x in full["Year"]] == ["2023", "2024", "2025"]
    assert len(full["Quarter"]) == 12 and len(full["Month"]) == 36
    part = complete_periods(date(2023, 1, 1), date(2025, 12, 15))
    assert part["Year"][-1][0] == "2024" and part["Quarter"][-1][0] == "2025-Q3"
    assert part["Month"][-1][0] == "2025-11"


def test_the_backend_summary_shares_the_template_cache() -> None:
    be = fake_backend(followups=True, insights=True)
    runner = be.runner  # type: ignore[attr-defined]
    pair = summary_pair(date(2025, 1, 1), date(2025, 12, 31))
    cold = be.summary(pair)
    n = len(runner.calls)
    warm = be.summary(pair)
    assert n == cold.queries and len(runner.calls) == n  # the second run reaches no database
    assert warm.to_markdown() == cold.to_markdown()
