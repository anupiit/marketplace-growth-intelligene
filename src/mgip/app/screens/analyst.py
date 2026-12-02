"""B. AI Business Analyst.

Guided questions (offline, full verified pipeline) and plain-English questions (configured
language model). Only verified Phase 7D answers are shown. With ANALYST_INSIGHTS enabled, an answer
also lists Phase 9D follow-up questions; a chosen one runs through the same guided pipeline."""

from __future__ import annotations

from typing import Any

import streamlit as st

from mgip.agent.errors import AgentError
from mgip.agent.graph.workflow import AgentResponse
from mgip.agent.llm.schemas import IntentProposal
from mgip.app.components.answer import render_response
from mgip.app.components.common import disclaimer, guarded, header
from mgip.app.services.backend import Backend, Style
from mgip.app.services.views import full_years
from mgip.app.state import LAST_RESPONSE, recall, remember

INTENTS = {
    "Value of a KPI": "kpi_value",
    "Compare two years": "compare_periods",
    "Trend over time": "trend",
    "Ranking (top / bottom)": "ranking",
    "Share by segment": "contribution",
    "Where did it change? (explain change)": "explain_change",
    "Definition of a KPI": "kpi_definition",
}
MIN_YEARS_TO_COMPARE = 2
ASKED_PLANS = "analyst_asked_plans"  # Phase 9D: answered plan ids only (never question text)
MAX_ASKED = 50
NEEDS_DIMENSION = {"ranking", "contribution", "explain_change"}
DIMENSIONS = {  # 7C breakdown -> IntentProposal.breakdown (same names)
    "top_category": "Top-level category",
    "seller": "Seller",
    "order_status": "Order status",
    "cancellation_reason": "Cancellation reason",
    "carrier": "Carrier",
    "shipping_method": "Shipping method",
    "session_dimension": "Session dimension",
}
EXAMPLES = (
    "What was GMV in 2025?",
    "How did the take rate change between 2024 and 2025?",
    "Which top-level categories had the highest return rate in 2025?",
    "Where did on-time delivery change by carrier between 2024 and 2025?",
    "Show the quarterly trend of the cancellation rate.",
    "What share of NMV came from each category in 2025?",
    "How is the 90-day repeat purchase rate defined?",
)


def render(backend: Backend) -> None:
    header(
        "AI Business Analyst",
        "Ask about the 17 approved KPIs. Every number is computed by code from "
        "approved queries and verified before it is shown.",
    )
    window = guarded(backend.window, "Dataset")
    if window is None:
        return
    style = (
        st.segmented_control(
            "Answer style", ["concise", "detailed"], default="concise", key="analyst-style"
        )
        or "concise"
    )
    guided, free = st.tabs(["Guided question (works offline)", "Ask in plain English"])
    with guided:
        _guided(backend, window, style)
    with free:
        _free(backend, style)
    last = recall(LAST_RESPONSE)
    if last is not None:
        st.divider()
        render_response(last, backend.layer.catalog.synthetic_data_disclaimer)
        _follow_ups(backend, last, style)
    else:
        disclaimer(backend.layer.catalog.synthetic_data_disclaimer)


def _guided(backend: Backend, window: Any, style: str) -> None:
    layer = backend.layer
    names = {layer.definition(k).name: k for k in layer.kpi_ids}
    c1, c2 = st.columns(2)
    intent = INTENTS[c1.selectbox("Question type", list(INTENTS), key="g-intent")]
    kpi = names[c2.selectbox("KPI", list(names), key="g-kpi")]
    offered = {t.breakdown for t in layer.templates_for(kpi)}
    proposal: dict[str, Any] = {"intent": intent, "kpi": kpi}
    years = [y for y in full_years(window)]
    labels = [y.label for y in years]
    if intent in NEEDS_DIMENSION:
        dims = [
            d
            for d in DIMENSIONS
            if d in offered or (d == "session_dimension" and "session_dimension" in offered)
        ]
        if not dims:
            st.warning(f"{layer.definition(kpi).name} has no approved breakdown dimension.")
            return
        dim: str = st.selectbox("By", dims, format_func=lambda d: DIMENSIONS[d], key="g-dim")
        proposal["breakdown"] = dim
        if dim == "session_dimension":
            proposal["session_dimension"] = st.selectbox(
                "Session dimension",
                ["channel", "device_type", "landing_page_type", "visitor_type"],
                key="g-sdim",
            )
    if intent == "ranking":
        a, b = st.columns(2)
        proposal["order"] = (
            "top"
            if a.radio("Order", ["Highest", "Lowest"], horizontal=True, key="g-order") == "Highest"
            else "bottom"
        )
        proposal["n"] = int(b.number_input("How many", 1, 50, 10, key="g-n"))
    if intent == "trend":
        proposal["grain"] = st.radio("Grain", ["month", "quarter"], horizontal=True, key="g-grain")
    if intent in ("kpi_value", "ranking", "contribution") and labels:
        y = st.selectbox("Period", ["Full history", *labels], index=len(labels), key="g-year")
        if y != "Full history":
            proposal["period"] = {"start": f"{y}-01-01", "end": f"{y}-12-31"}
    if intent in ("compare_periods", "explain_change"):
        if len(labels) < MIN_YEARS_TO_COMPARE:
            st.warning("Two full years are needed for a comparison.")
            return
        a, b = st.columns(2)
        cur = a.selectbox("Year", labels, index=len(labels) - 1, key="g-cur")
        prev = b.selectbox("Compared with", labels, index=len(labels) - 2, key="g-prev")
        proposal["period"] = {"start": f"{cur}-01-01", "end": f"{cur}-12-31"}
        proposal["comparison_period"] = {"start": f"{prev}-01-01", "end": f"{prev}-12-31"}
    if st.button("Get verified answer", type="primary", key="g-submit"):
        with st.spinner("Running approved queries and verifying the answer..."):
            try:
                remember(
                    LAST_RESPONSE,
                    backend.ask_guided(IntentProposal.model_validate(proposal), _style(style)),
                )
            except AgentError as exc:
                st.error(exc.user_message)


def _free(backend: Backend, style: str) -> None:
    ok, status = backend.llm_status()
    (st.success if ok else st.info)(status)
    st.caption("Example questions:")
    cols = st.columns(2)
    for i, ex in enumerate(EXAMPLES):
        if cols[i % 2].button(ex, key=f"ex-{i}", width="stretch"):
            st.session_state["free-question"] = ex
    question = st.text_area(
        "Your question",
        max_chars=2000,
        key="free-question",
        placeholder="e.g. Which carriers had the lowest on-time rate in 2025?",
    )
    if st.button("Ask", type="primary", disabled=not ok or not question.strip(), key="free-submit"):
        with st.spinner("Interpreting the question, running approved queries and verifying..."):
            try:
                remember(LAST_RESPONSE, backend.ask(question, _style(style)))
            except AgentError as exc:
                st.error(exc.user_message)


def _follow_ups(backend: Backend, last: AgentResponse, style: str) -> None:
    """Phase 9D: suggested next questions; nothing runs until one is chosen."""
    fs = last.follow_ups
    if fs is None or last.outcome != "answered":
        return
    asked: list[str] = list(recall(ASKED_PLANS, []))
    if fs.current_plan_id is not None and fs.current_plan_id not in asked:
        asked.append(fs.current_plan_id)
        remember(ASKED_PLANS, asked[-MAX_ASKED:])
    shown = [s for s in fs.suggestions if s.plan_id not in asked]
    if not shown:
        return
    st.markdown("#### Suggested next questions")
    st.caption(
        "Each suggestion was checked against the approved query templates and runs through the "
        "same verified pipeline. Suggestions are questions, not findings; nothing runs until you "
        "choose one."
    )
    for s in shown:
        if st.button(s.question, key=f"fu-{s.id}", help=s.rationale, width="stretch"):
            with st.spinner("Running approved queries and verifying the answer..."):
                try:
                    resp = backend.ask_guided(s.proposal, _style(style), origin=f"follow_up:{s.id}")
                except AgentError as exc:
                    st.error(exc.user_message)
                    return
            remember(LAST_RESPONSE, resp)
            st.rerun()


def _style(value: str) -> Style:
    return "detailed" if value == "detailed" else "concise"
