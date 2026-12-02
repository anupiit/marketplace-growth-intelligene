"""E. Seller Performance & Risk.

Rule-based quality (observed), kept apart from ML risk (estimated)."""

from __future__ import annotations

from datetime import date

import streamlit as st

from mgip.app.components import charts
from mgip.app.components.common import disclaimer, guarded, header, metric, notes, pending
from mgip.app.components.controls import month_starts, year_picker
from mgip.app.services.backend import Backend
from mgip.app.services.views import frame, kpi_card
from mgip.app.styles import TIER_STATUS


def render(backend: Backend) -> None:
    header(
        "Seller Performance & Risk",
        "Observed seller quality from the approved rules, seller rankings and "
        "drill-downs. ML risk estimates are a separate, clearly labelled topic.",
    )
    layer, disc = backend.layer, backend.layer.catalog.synthetic_data_disclaimer
    window = guarded(backend.window, "Dataset")
    if window is None:
        return
    snaps = [d for d in month_starts(window) if d > date.fromisoformat(window.window_start)]
    latest, before = snaps[-1].isoformat(), snaps[-2].isoformat()

    st.subheader("Rule-based seller quality (observed)")
    a, b = st.columns([1, 2])
    with a:
        card = guarded(
            lambda: kpi_card(
                backend.run("seller_defect_rate.total", {"snapshot_date": latest}),
                backend.run("seller_defect_rate.total", {"snapshot_date": before}),
                disc,
            ),
            "Seller defect rate",
        )
        if card:
            metric(card, layer.definition("seller_defect_rate").direction)
            st.caption(
                f"Pooled over sellers with at least 20 lines, snapshot {latest} vs {before}."
            )
    with b:
        trend = guarded(lambda: backend.run("seller_defect_rate.trend", {}), "Defect trend")
        if trend is not None:
            charts.line(frame(trend), "Pooled seller defect rate per monthly snapshot")
    top = guarded(
        lambda: backend.run(
            "seller_defect_rate.by_seller",
            {"snapshot_date": latest, "limit": 15, "sort": "highest"},
        ),
        "Highest defect rates",
    )
    if top is not None:
        df = frame(top)
        if "risk_tier" in df.columns:
            df["tier"] = [f"{t} ({TIER_STATUS.get(t) or 'not rated'})" for t in df["risk_tier"]]
        charts.bars(
            df, f"Highest seller defect rates at snapshot {latest} (sellers with enough data)"
        )
        charts.table(
            df,
            {
                "key": "Seller",
                "value_text": "Defect rate",
                "numerator": "Defect lines",
                "denominator": "Lines",
                "tier": "Rule tier",
            },
        )
        notes(
            top.metadata["notes"],
            [c for c in top.metadata["caveats"] if c["id"] != "synthetic_data"],
        )

    st.subheader("Seller drill-down")
    first = (
        int(top.records()[0]["seller_id"]) if top is not None and top.metadata["row_count"] else 1
    )
    sid = int(st.number_input("Seller id", min_value=1, value=first, step=1, key="sel-id"))
    one = guarded(
        lambda: backend.run(
            "seller_defect_rate.by_seller", {"snapshot_date": latest, "seller_id": sid, "limit": 1}
        ),
        "Seller",
    )
    if one is not None and one.metadata["row_count"]:
        rec = one.records()[0]
        c1, c2, c3 = st.columns(3)
        c1.metric("Seller", str(rec.get("seller_name")))
        c2.metric("Defect rate", frame(one)["value_text"].iloc[0])
        c3.metric("Rule tier", str(rec.get("risk_tier")).replace("_", " "))
        st.caption(
            f"Window {rec.get('window_start')} to {rec.get('window_end')}; "
            f"{rec.get('denominator')} lines."
        )
        mix = guarded(
            lambda: backend.run("nmv.by_top_category", {"seller_id": sid}), "Category mix"
        )
        if mix is not None:
            charts.bars(frame(mix), "This seller's NMV by top-level category (full history)")
    elif one is not None:
        st.info("No seller with this id at the latest snapshot; this is not a value of zero.")

    st.subheader("Seller rankings")
    period, _ = year_picker(window, "sel-year")
    a, b = st.columns(2)
    with a:
        r = guarded(
            lambda: backend.run(
                "nmv.by_seller", period.params() | {"limit": 10, "sort": "highest"}
            ),
            "NMV",
        )
        if r is not None:
            charts.bars(frame(r), f"Highest NMV sellers, {period.label} (USD)")
    with b:
        r = guarded(
            lambda: backend.run(
                "on_time_delivery_rate.by_seller", period.params() | {"limit": 10, "sort": "lowest"}
            ),
            "On-time",
        )
        if r is not None:
            charts.bars(
                frame(r),
                f"Lowest on-time delivery rate, {period.label} (at least 20 due shipments)",
            )

    st.subheader("ML risk estimates (predicted)")
    concept = next(c for c in layer.catalog.concepts if c.id == "rule_tier_vs_ml_probability")
    st.markdown(f"**{concept.title}.** {concept.explanation}")
    st.markdown(
        "**Prediction target (90 days).** The model estimates the probability that a seller "
        "who is low or medium risk at snapshot T reaches the rule tier 'high' at any of the next "
        "three monthly snapshots (about 90 days). It is trained on synthetic history only, so "
        "estimates are illustrations of the method, not guarantees."
    )
    pending(
        "Risk-tier distribution and ML probabilities",
        "No approved query template exists for these yet.",
        ["bi_seller_risk_latest", "bi_ml_predictions", "bi_ml_model_current"],
        ["seller_risk.tier_distribution", "seller_ml_risk.by_seller"],
    )
    disclaimer(disc)
