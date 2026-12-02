"""C. KPI Explorer: all 17 approved KPIs, their definitions, and any supported query."""

from __future__ import annotations

import streamlit as st

from mgip.agent.errors import AgentError, ErrorCode
from mgip.app.components import charts
from mgip.app.components.common import disclaimer, guarded, header, notes
from mgip.app.components.controls import template_form
from mgip.app.services.backend import Backend
from mgip.app.services.views import frame

SAFE_DETAIL = {ErrorCode.E_TEMPLATE_PARAM, ErrorCode.E_UNSUPPORTED}  # our own validation messages


def matches(backend: Backend, query: str) -> list[str]:
    q = " ".join(query.lower().split())
    layer = backend.layer
    return [
        k
        for k in layer.kpi_ids
        if not q
        or q in k.replace("_", " ")
        or q in layer.definition(k).name.lower()
        or any(q in a for a in layer.context(k).aliases)
    ]


def render(backend: Backend) -> None:
    header(
        "KPI Explorer",
        "The 17 approved KPIs: definitions, rules and the queries each one supports.",
    )
    layer = backend.layer
    query = st.text_input(
        "Search by name or alias", placeholder="e.g. aov, conversion, sla", key="kx-search"
    )
    found = matches(backend, query)
    if not found:
        st.info("No approved KPI matches this search.")
        return
    kpi = st.selectbox("KPI", found, format_func=lambda k: layer.definition(k).name, key="kx-kpi")
    card = layer.kpi_card(kpi)

    left, right = st.columns([3, 2])
    with left:
        st.subheader(card["name"])
        st.markdown(card["business_meaning"])
        st.markdown(f"**Formula** `{card['formula']}`")
        st.markdown(f"**Numerator** {card['numerator']}")
        st.markdown(f"**Denominator** {card['denominator'] or 'none (a sum or count)'}")
        st.markdown(f"**NULL handling** {card['null_handling']} {card['null_vs_zero']}")
        st.markdown(f"**Minimum population** {card['minimum_population']}")
    with right:
        st.markdown(
            "**Aliases** "
            + " ".join(f'<span class="mgip-tag">{a}</span>' for a in card["aliases"]),
            unsafe_allow_html=True,
        )
        st.markdown(
            f"**Unit** {card['unit']} &nbsp; **Direction** {card['direction'].replace('_', ' ')}"
        )
        st.markdown(f"**Time basis** {card['time_basis']['description']}")
        st.markdown("**Supported breakdowns** " + ", ".join(card["breakdowns"]))
        st.markdown("**Filters** " + (", ".join(card["filters"]) or "none"))
    with st.expander("Edge cases, limitations and caveats"):
        for x in (*card["edge_cases"], *card["limitations"]):
            st.markdown(f"- {x}")
        for c in card["caveats"]:
            st.markdown(f"- *{c['text']}*")
    if card["unsupported"]:
        with st.expander("Not supported (and why)"):
            for u in card["unsupported"]:
                st.markdown(f"- **{', '.join(u['dimensions'])}**: {u['reason']}")
    with st.expander("Example questions"):
        for q in card["example_questions"]:
            st.markdown(f"- {q}")

    st.subheader("Run a supported query")
    window = guarded(backend.window, "Dataset")
    if window is None:
        return
    templates = {t.breakdown: t for t in layer.templates_for(kpi)}
    breakdown = st.selectbox("Breakdown", list(templates), key=f"kx-b-{kpi}")
    t = templates[breakdown]
    st.caption(f"Approved template `{t.id}`: {t.title}")
    params = template_form(t, window, key=f"kx-{t.id}")
    if st.button("Run query", type="primary", key=f"kx-run-{t.id}"):
        try:
            res = backend.run(t.id, params)
        except AgentError as exc:
            st.warning(exc.detail if exc.code in SAFE_DETAIL and exc.detail else exc.user_message)
            return
        df = frame(res)
        if df.empty:
            st.info("No rows match this selection; this is not a value of zero.")
        elif "x" in df and df["x"].map(lambda v: hasattr(v, "year")).all() and len(df) > 1:
            charts.line(df, t.title)
        elif len(df) > 1:
            charts.bars(df, t.title)
        charts.table(
            df,
            {
                "key": "Row",
                "value_text": "Value",
                "numerator": "Numerator",
                "denominator": "Denominator",
                "status": "Status",
            },
        )
        st.caption(
            f"Parameters: {_params_text(res.metadata['parameters'])}. "
            f"Rows: {res.metadata['row_count']}."
            + (" Truncated." if res.metadata["truncated"] else "")
        )
        notes(res.metadata["notes"], res.metadata["caveats"])
    disclaimer(layer.catalog.synthetic_data_disclaimer)


def _params_text(params: dict[str, object]) -> str:
    used = {k: v for k, v in params.items() if v is not None}
    return ", ".join(f"{k}={v}" for k, v in used.items()) or "full history, no filters"
