"""D. Customer Intelligence: approved cohort-level aggregates only (no customer-level records)."""

from __future__ import annotations

import streamlit as st

from mgip.app.components import charts
from mgip.app.components.common import disclaimer, guarded, header, notes, pending, show_kpi
from mgip.app.services.backend import Backend
from mgip.app.services.views import frame


def render(backend: Backend) -> None:
    header(
        "Customer Intelligence",
        "Acquisition-cohort views of loyalty and value. Customer-level records "
        "are never shown; only approved aggregates.",
    )
    layer, disc = backend.layer, backend.layer.catalog.synthetic_data_disclaimer
    headline: list[tuple[str, dict[str, str | int]]] = [
        ("repeat_purchase_rate_90d.total", {}),
        ("cohort_retention_rate.total", {"months_since_first_order": 1}),
        ("customer_nmv_12m.total", {}),
    ]
    for col, (tid, params) in zip(st.columns(3), headline, strict=True):
        with col:
            show_kpi(backend, tid, params)
    st.caption("Pooled over all eligible cohorts. Month-1 retention is the approved headline KPI.")

    st.subheader("Cohort retention")
    a, b = st.columns(2)
    with a:
        curve = guarded(
            lambda: backend.run("cohort_retention_rate.curve", {"max_months": 12}),
            "Retention curve",
        )
        if curve is not None:
            charts.bars(
                frame(curve).assign(key=lambda d: "Month " + d["x"].astype(str)),
                "Retention by months since first order (pooled, fully observed cohorts)",
            )
    with b:
        n = st.slider("Retention month N", 1, 12, 3, key="cust-n")
        by = guarded(
            lambda: backend.run("cohort_retention_rate.by_cohort", {"months_since_first_order": n}),
            "Retention",
        )
        if by is not None:
            charts.line(frame(by), f"Month-{n} retention by acquisition cohort")
            st.caption("Gaps are censored cohorts (not yet observable), never zero.")
            notes(by.metadata["notes"], [])

    st.subheader("Repeat purchase and customer value")
    a, b = st.columns(2)
    with a:
        rep = guarded(
            lambda: backend.run("repeat_purchase_rate_90d.by_cohort", {}), "Repeat purchase"
        )
        if rep is not None:
            charts.line(frame(rep), "90-day repeat purchase rate by cohort")
    with b:
        clv = guarded(lambda: backend.run("customer_nmv_12m.by_cohort", {}), "Customer NMV")
        if clv is not None:
            charts.line(frame(clv), "Historical 12-month NMV per customer by cohort (USD)")
    with st.expander("How to read these cohort views"):
        for cid in (
            "censored_vs_zero_retention",
            "observed_vs_forward_churn",
            "restated_vs_point_in_time",
        ):
            c = next(x for x in layer.catalog.concepts if x.id == cid)
            st.markdown(f"**{c.title}.** {c.explanation}")

    st.subheader("Segments, purchase occasions and churn")
    reason = "No approved query template exists for these aggregates yet."
    pending(
        "RFM segments",
        reason,
        ["v_customer_segment_summary", "v_customer_value_by_segment"],
        ["customer_segments.by_segment", "customer_segments.value_share"],
    )
    pending(
        "Purchase occasions",
        reason,
        ["v_repeat_by_occasion_rank"],
        ["purchase_occasions.repeat_by_rank"],
    )
    pending(
        "Churn and survival",
        reason,
        ["v_customer_state_summary", "v_customer_churn_outcomes"],
        ["customer_churn.state_summary", "customer_churn.forward_outcomes"],
    )
    disclaimer(disc)
