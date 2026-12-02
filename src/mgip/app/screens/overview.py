"""A. Executive Overview: headline KPIs with year-on-year change, and monthly trends."""

from __future__ import annotations

from functools import partial

import pandas as pd
import streamlit as st

from mgip.app.components import charts
from mgip.app.components.common import disclaimer, guarded, header, notes, show_kpi
from mgip.app.components.controls import year_picker
from mgip.app.services.backend import Backend
from mgip.app.services.views import frame

HEADLINE = (
    "gmv",
    "nmv",
    "net_revenue",
    "take_rate",
    "order_count",
    "aov",
    "session_conversion_rate",
    "on_time_delivery_rate",
)


def render(backend: Backend) -> None:
    header(
        "Executive Overview",
        "Headline marketplace KPIs for a calendar year, compared with the year before.",
    )
    window = guarded(backend.window, "Dataset")
    if window is None:
        return
    period, previous = year_picker(window, "overview-year")
    disc = backend.layer.catalog.synthetic_data_disclaimer

    for row in (HEADLINE[:4], HEADLINE[4:]):
        for col, kpi in zip(st.columns(4), row, strict=True):
            with col:
                show_kpi(
                    backend,
                    f"{kpi}.total",
                    dict(period.params()),
                    dict(previous.params()) if previous else None,
                )
    if previous:
        st.caption(
            f"Change versus {previous.label}. Rates change in percentage points (pp). "
            "Arrow colours follow each KPI's approved direction."
        )

    st.subheader("Monthly trends")
    span = {
        "month_from": (previous or period).start.isoformat(),
        "month_to": period.end.replace(day=1).isoformat(),
    }
    value, volume, service = st.tabs(["Value", "Orders and basket", "Conversion and delivery"])
    with value:
        a, b = st.columns([3, 2])
        parts = []
        for kpi, short in (("gmv", "GMV"), ("nmv", "NMV")):
            res = guarded(partial(backend.run, f"{kpi}.monthly", span), kpi)
            if res is not None:
                parts.append(frame(res).assign(series=short))
        with a:
            if parts:
                charts.line(pd.concat(parts), "GMV and NMV by month (USD)", series="series")
        with b:
            rev = guarded(partial(backend.run, "net_revenue.monthly", span), "net_revenue")
            if rev is not None:
                charts.line(frame(rev), "Platform net revenue by month (USD)")
        st.caption(
            "GMV is demand before cancellations and refunds; NMV is what customers kept; platform "
            "net revenue is the commission on NMV. Recent months can still fall as refunds arrive."
        )
    with volume:
        a, b = st.columns(2)
        with a:
            res = guarded(lambda: backend.run("order_count.monthly", span), "Orders")
            if res is not None:
                charts.line(frame(res), "Orders placed by month")
        with b:
            res = guarded(lambda: backend.run("aov.monthly", span), "AOV")
            if res is not None:
                charts.line(frame(res), "Average order value by month (USD)")
    with service:
        a, b = st.columns(2)
        with a:
            res = guarded(
                lambda: backend.run("session_conversion_rate.monthly", span), "Conversion"
            )
            if res is not None:
                charts.line(frame(res), "Session conversion rate by month")
                notes(*_n(res))
        with b:
            res = guarded(lambda: backend.run("on_time_delivery_rate.monthly", span), "On-time")
            if res is not None:
                charts.line(frame(res), "On-time delivery rate by promised month")
                notes(*_n(res))
    disclaimer(disc)


def _n(res: object) -> tuple[list[str], list[dict[str, str]]]:
    md = res.metadata  # type: ignore[attr-defined]
    return list(md["notes"]), [c for c in md["caveats"] if c["id"] != "synthetic_data"]
