"""Inputs (Phase 7F): period pickers and a parameter form generated from the Phase 7C registry.

Every value the user enters is validated again by the 7C ``bind_params`` when the backend runs the
template. The form only offers what the approved template accepts.
"""

from __future__ import annotations

from datetime import date
from typing import Any

import streamlit as st

from mgip.agent.analysis.evidence import next_month
from mgip.agent.graph.workflow import DatasetWindow
from mgip.agent.semantic.templates import PARAMS, QueryTemplate
from mgip.app.services.views import Period, full_years, whole_window

MAX_INPUT = 100


def year_picker(
    window: DatasetWindow, key: str, label: str = "Year"
) -> tuple[Period, Period | None]:
    years = full_years(window)
    if not years:
        return whole_window(window), None
    labels = [y.label for y in years]
    chosen = st.selectbox(label, labels, index=len(labels) - 1, key=key)
    i = labels.index(chosen)
    return years[i], (years[i - 1] if i > 0 else None)


def month_starts(window: DatasetWindow) -> list[date]:
    first, end = date.fromisoformat(window.window_start), date.fromisoformat(window.data_end)
    out, d = [], first.replace(day=1)
    while d <= end:
        out.append(d)
        d = next_month(d)
    return out


def template_form(  # noqa: PLR0912 (one branch per parameter kind)
    t: QueryTemplate, window: DatasetWindow, key: str
) -> dict[str, Any]:
    """Widgets for exactly the parameters this approved template accepts."""
    params: dict[str, Any] = {}
    names = set(t.params)
    periods = ["Full history"] + [y.label for y in full_years(window)]
    if names & {"period_start", "month_from", "cohort_from", "snapshot_from"}:
        what = "Cohorts" if "cohort_from" in names else "Period"
        choice = st.selectbox(what, periods, key=f"{key}-period")
        if choice != "Full history":
            y = int(choice)
            if "period_start" in names:
                params |= {"period_start": f"{y}-01-01", "period_end": f"{y}-12-31"}
            for lo, hi in (
                ("month_from", "month_to"),
                ("cohort_from", "cohort_to"),
                ("snapshot_from", "snapshot_to"),
            ):
                if lo in names:
                    params |= {lo: f"{y}-01-01", hi: f"{y}-12-01"}
    if "snapshot_date" in names:
        snaps = [d for d in month_starts(window) if d > date.fromisoformat(window.window_start)]
        snap = st.selectbox(
            "Rule snapshot", [d.isoformat() for d in reversed(snaps)], key=f"{key}-snap"
        )
        params["snapshot_date"] = snap
    for name in t.params:
        spec = PARAMS[name]
        if name in (
            "period_start",
            "period_end",
            "month_from",
            "month_to",
            "cohort_from",
            "cohort_to",
            "snapshot_from",
            "snapshot_to",
            "snapshot_date",
        ):
            continue
        label = name.replace("_", " ").capitalize()
        if spec.kind == "enum":
            options = list(spec.choices)
            default = options.index(spec.default) if spec.default in options else 0
            params[name] = st.selectbox(label, options, index=default, key=f"{key}-{name}")
        elif spec.kind == "int" and name == "seller_id":
            sid = int(
                st.number_input(
                    "Seller id (optional)", min_value=0, value=0, step=1, key=f"{key}-{name}"
                )
            )
            if sid:
                params[name] = sid
        elif spec.kind == "int":
            low = int(spec.minimum or 1)
            high = min(
                int(spec.maximum or MAX_INPUT), MAX_INPUT if name != "min_population" else 1000
            )
            start = int(spec.default) if isinstance(spec.default, int) else low
            params[name] = int(
                st.number_input(
                    label, min_value=low, max_value=high, value=start, key=f"{key}-{name}"
                )
            )
        elif spec.kind == "slug":
            text = st.text_input(f"{label} (optional, e.g. electronics)", key=f"{key}-{name}")
            if text.strip():
                params[name] = text.strip()
    return params
