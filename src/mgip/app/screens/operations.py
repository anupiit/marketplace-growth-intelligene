"""F. Operations & Fulfilment: cancellations, returns, delivery time and the on-time SLA."""

from __future__ import annotations

import streamlit as st

from mgip.app.components import charts
from mgip.app.components.common import disclaimer, guarded, header, notes, show_kpi
from mgip.app.components.controls import year_picker
from mgip.app.services.backend import Backend
from mgip.app.services.views import frame, shares

OPS = ("cancellation_rate", "return_rate", "avg_delivery_days", "on_time_delivery_rate")


def render(backend: Backend) -> None:
    header(
        "Operations & Fulfilment",
        "Cancellations, returns, delivery speed and the delivery promise.",
    )
    disc = backend.layer.catalog.synthetic_data_disclaimer
    window = guarded(backend.window, "Dataset")
    if window is None:
        return
    period, previous = year_picker(window, "ops-year")
    for col, kpi in zip(st.columns(4), OPS, strict=True):
        with col:
            show_kpi(
                backend,
                f"{kpi}.total",
                dict(period.params()),
                dict(previous.params()) if previous else None,
            )

    span = period.months()
    t1, t2, t3 = st.tabs(["Cancellations", "Returns", "Delivery"])
    with t1:
        a, b = st.columns(2)
        with a:
            m = guarded(lambda: backend.run("cancellation_rate.monthly", span), "Cancellations")
            if m is not None:
                charts.line(frame(m), f"Cancellation rate by month, {period.label}")
        with b:
            r = guarded(
                lambda: backend.run("cancellation_rate.by_cancellation_reason", period.params()),
                "Reasons",
            )
            if r is not None:
                rows = shares(r, disc)
                st.markdown(
                    f"**Cancellation reasons, {period.label}** "
                    "(each reason's contribution to the rate)"
                )
                st.dataframe(
                    [
                        {
                            "Reason": s.label,
                            "Contribution to rate": s.value_text,
                            "Share of cancellations": s.share_text,
                        }
                        for s in rows
                    ],
                    hide_index=True,
                    width="stretch",
                )
    with t2:
        a, b = st.columns(2)
        with a:
            m = guarded(lambda: backend.run("return_rate.monthly", span), "Returns")
            if m is not None:
                charts.line(frame(m), f"Item return rate by order month, {period.label}")
                notes(m.metadata["notes"], [])
        with b:
            c = guarded(
                lambda: backend.run("return_rate.by_top_category", period.params()),
                "Returns by category",
            )
            if c is not None:
                charts.bars(frame(c), f"Return rate by top-level category, {period.label}")
    with t3:
        a, b = st.columns(2)
        with a:
            m = guarded(lambda: backend.run("on_time_delivery_rate.monthly", span), "On-time")
            if m is not None:
                charts.line(frame(m), f"On-time delivery rate by promised month, {period.label}")
            c = guarded(
                lambda: backend.run("on_time_delivery_rate.by_carrier", period.params()), "Carriers"
            )
            if c is not None:
                charts.bars(frame(c), "On-time rate by carrier")
        with b:
            m = guarded(lambda: backend.run("avg_delivery_days.monthly", span), "Delivery days")
            if m is not None:
                df = frame(m)
                charts.line(df, f"Average delivery days by delivery month, {period.label}")
                charts.table(
                    df,
                    {
                        "key": "Month",
                        "value_text": "Average",
                        "median_delivery_days": "Median",
                        "p90_delivery_days": "P90",
                    },
                )
            s = guarded(
                lambda: backend.run("avg_delivery_days.by_shipping_method", period.params()),
                "Methods",
            )
            if s is not None:
                charts.bars(frame(s), "Average delivery days by shipping method")
    st.caption(
        "Delivery KPIs are measured per seller shipment and are not split by product category."
    )
    disclaimer(disc)
