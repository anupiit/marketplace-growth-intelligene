"""Business Performance Summary (Phase 9E; shown only when ANALYST_INSIGHTS is enabled).

Six sections assembled on demand from verified answers to approved questions (no SQL, no KPI
arithmetic, no language model here). Insights, their root-cause explorations and follow-up questions
come from the Phase 9B-9D engines; a chosen follow-up runs through the guided analyst.
"""

from __future__ import annotations

from datetime import date, timedelta
from typing import Any

import pandas as pd
import streamlit as st

from mgip.agent.errors import AgentError
from mgip.agent.intel.model import InsightReport
from mgip.agent.intel.summary import (
    POPULATION_LABELS,
    BusinessSummary,
    KpiLine,
    Section,
    SummaryPeriodError,
    population_text,
    summary_pair,
)
from mgip.agent.verify import render_value
from mgip.app.components.answer import render_response
from mgip.app.components.common import disclaimer, header, metric
from mgip.app.services.backend import Backend
from mgip.app.services.views import KpiCard
from mgip.app.state import recall, remember

SUMMARY = "summary_last"
SUMMARY_ANSWER = "summary_follow_up_answer"
STATUS = {"complete": "Complete", "partial": "Partial: see the notes", "unavailable": "Unavailable"}
QUARTERS = ((1, 3), (4, 6), (7, 9), (10, 12))


def render(backend: Backend) -> None:
    header(
        "Business Performance Summary",
        "Six business areas in one report. Every number is a verified answer from the approved "
        "query templates; insights and next questions come from the rule-based engines.",
    )
    disc = backend.layer.catalog.synthetic_data_disclaimer
    disclaimer(disc)
    if not backend.insights_enabled():
        st.info("The summary is disabled (set ANALYST_INSIGHTS=true to enable it).")
        return
    w = backend.window()
    first, end = date.fromisoformat(w.window_start), date.fromisoformat(w.data_end)
    periods = complete_periods(first, end)
    c1, c2, c3 = st.columns(3)
    kind = c1.radio("Period type", list(periods), horizontal=True, key="s-kind")
    options = periods[kind]
    if not options:
        st.warning(f"No complete {kind.lower()} inside the data window.")
        return
    label = c2.selectbox("Period", [o[0] for o in options], index=len(options) - 1, key="s-p")
    how = c3.radio("Compared with", ["Same period one year earlier", "Preceding period"],
                   key="s-cmp")  # fmt: skip
    start, stop = next((a, b) for lab, a, b in options if lab == label)
    pair = summary_pair(start, stop, "year_earlier" if how.startswith("Same") else "preceding")
    st.caption(
        f"Current period {pair.current_start} to {pair.current_end}; comparison period "
        f"{pair.previous_start} to {pair.previous_end} (both inclusive). Data window {first} to "
        f"{end} (exclusive)."
    )
    if st.button("Build summary", type="primary", key="s-build"):
        with st.spinner("Running approved queries and verifying every value..."):
            try:
                remember(SUMMARY, backend.summary(pair))
                remember(SUMMARY_ANSWER, None)
            except SummaryPeriodError as exc:
                st.warning(str(exc))
            except AgentError as exc:
                st.error(exc.user_message)
    s: BusinessSummary | None = recall(SUMMARY)
    if s is not None:
        show(backend, s)
    disclaimer(disc)


def complete_periods(first: date, end: date) -> dict[str, list[tuple[str, date, date]]]:
    """Calendar years, quarters and months fully inside the window (data end exclusive)."""
    out: dict[str, list[tuple[str, date, date]]] = {"Year": [], "Quarter": [], "Month": []}
    for y in range(first.year, end.year + 1):
        a, b = date(y, 1, 1), date(y, 12, 31)
        if a >= first and b < end:
            out["Year"].append((str(y), a, b))
        for q, (m0, m1) in enumerate(QUARTERS, start=1):
            a, b = date(y, m0, 1), _month_end(date(y, m1, 1))
            if a >= first and b < end:
                out["Quarter"].append((f"{y}-Q{q}", a, b))
        for m in range(1, 13):
            a, b = date(y, m, 1), _month_end(date(y, m, 1))
            if a >= first and b < end:
                out["Month"].append((f"{y}-{m:02d}", a, b))
    return out


def _month_end(d: date) -> date:
    return date(d.year + d.month // 12, d.month % 12 + 1, 1) - timedelta(days=1)


def show(backend: Backend, s: BusinessSummary) -> None:
    st.divider()
    st.subheader(f"{s.current_label} compared with {s.previous_label}")
    st.markdown(f"**Status: {STATUS[s.status]}.** Rules version {s.rules_version}.")
    if not s.comparison_available:
        st.warning("The comparison period lies before the data window: values are shown for the "
                   "current period only (never as zero).")  # fmt: skip
    with st.container(border=True):
        st.markdown("#### Executive summary")
        for _, text in s.executive or [("", "No KPI change met the materiality thresholds.")]:
            st.markdown(f"- {text}")
        st.caption("Material changes use the insight rules' business thresholds, not a "
                   "statistical significance test.")  # fmt: skip
    for sec in s.sections:
        _section(backend, s, sec)
    if s.limitations:
        with st.expander("Limitations and unavailable data", expanded=False):
            for x in s.limitations:
                st.markdown(f"- {x}")
    st.caption(
        f"{s.template_calls} template calls, {s.queries} sent to the data service "
        f"({s.cache_hits} reused within the summary), {s.elapsed_ms:,.0f} ms."
    )
    answer = recall(SUMMARY_ANSWER)
    if answer is not None:
        st.divider()
        st.markdown("#### Answer to the chosen question")
        render_response(answer, backend.layer.catalog.synthetic_data_disclaimer)


def _section(backend: Backend, s: BusinessSummary, sec: Section) -> None:
    st.markdown(f"### {sec.spec.title}")
    st.caption(f"{sec.spec.question} Status: {STATUS[sec.status]}.")
    _cards(backend, sec)
    _breakdowns(sec)
    _insights(s, sec)
    with st.expander("Evidence and calculation details"):
        for x in sec.lines:
            if x.answer is not None:
                st.markdown(f"**{x.name}**: {x.answer.direct_answer}")
                _evidence(x.answer.evidence_table)
    _follow_ups(backend, sec)


def _cards(backend: Backend, sec: Section) -> None:
    shown = [x for x in sec.lines if x.status in ("compared", "current_only")]
    cols = st.columns(max(1, min(len(shown), 5)))
    for i, x in enumerate(shown):
        with cols[i % len(cols)]:
            metric(_card(x), backend.layer.definition(x.kpi).direction)
            if x.provisional:
                st.caption("Provisional: refunds may still arrive.")
            if x.material:
                st.caption("Material change.")
    for x in sec.lines:
        if x.kpi in POPULATION_LABELS and x.status in ("compared", "current_only"):
            st.caption(population_text(x))
        if x.status not in ("compared", "current_only"):
            st.info(f"**{x.name}**: {x.status.replace('_', ' ')} ({x.reason}).")
    for item, why in sec.spec.unavailable:
        st.caption(f"Not available: {item} ({why}).")


def _breakdowns(sec: Section) -> None:
    for b in sec.breakdowns:
        with st.expander(b.title):
            if b.answer is None:
                st.info(f"Unavailable: {b.reason}.")
                continue
            st.markdown(b.answer.direct_answer)
            for line in b.answer.key_findings:
                st.markdown(f"- {line}")
            _evidence(b.answer.evidence_table)


def _insights(s: BusinessSummary, sec: Section) -> None:
    rep = s.insight_report
    if not sec.insights or rep is None:
        return
    own = [o for o in rep.outcomes if o.insight in sec.insights]
    sub = InsightReport(rep.pair, rep.rules_version, rep.bundle, own, rep.priority)
    with st.expander(f"Insights ({len(sec.insights)})", expanded=True):
        st.markdown(sub.to_markdown())
        for ins in sec.insights:
            if ins.diagnosis is not None:
                st.markdown(ins.diagnosis.to_markdown())


def _follow_ups(backend: Backend, sec: Section) -> None:
    if not sec.follow_ups:
        return
    st.markdown("**Suggested next questions**")
    for fu in sec.follow_ups:
        if st.button(fu.question, key=f"s-fu-{fu.id}", help=fu.rationale, width="stretch"):
            with st.spinner("Running approved queries and verifying the answer..."):
                try:
                    resp = backend.ask_guided(fu.proposal, origin=f"follow_up:{fu.id}")
                except AgentError as exc:
                    st.error(exc.user_message)
                    return
            remember(SUMMARY_ANSWER, resp)
            st.rerun()


def _evidence(rows: Any) -> None:
    if not rows:
        return
    df = pd.DataFrame(list(rows))
    cols = ["id", "metric", "subject", "period", "operation", "value", "sources"]
    st.dataframe(df[[c for c in cols if c in df.columns]], hide_index=True, width="stretch")


def _card(x: KpiLine) -> KpiCard:
    cur = x.ev(x.current_id)
    change, pct = x.ev(x.change_id), x.ev(x.change_pct_id)
    if cur is None:  # pragma: no cover (only compared / current-only lines are shown as cards)
        raise ValueError(x.kpi)
    ids = tuple(i for i in (x.current_id, x.previous_id, x.change_id, x.change_pct_id) if i)
    return KpiCard(
        kpi_id=x.kpi,
        name=x.name,
        value=cur.formatted(),
        period=cur.period.label if cur.period else "",
        change=render_value(change) if change is not None else None,
        change_pct=render_value(pct) if pct is not None else None,
        assessment=change.assessment if change is not None else None,
        direction=change.direction if change is not None else None,
        template_id=", ".join(cur.template_ids),
        evidence_ids=ids,
        caveat_ids=tuple(sorted(x.bundle.required_caveats())) if x.bundle else (),
    )
