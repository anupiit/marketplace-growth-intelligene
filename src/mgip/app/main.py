"""MGIP Streamlit app (Phase 7F). Run with:  streamlit run src/mgip/app/main.py   (or: mgip app)

Six pages over the approved backend only: Phase 7C templates through the 7B executor, Phase 7D
evidence and verification, and the Phase 7E analyst. No SQL, credentials or KPI arithmetic here.
"""

from __future__ import annotations

import logging
from collections.abc import Callable

import streamlit as st

from mgip.app.screens import (
    analyst,
    customers,
    kpi_explorer,
    operations,
    overview,
    sellers,
    summary,
)
from mgip.app.services.backend import Backend
from mgip.app.state import get_backend
from mgip.app.styles import CSS


def _page(render: Callable[[Backend], None], backend: Backend) -> Callable[[], None]:
    def run() -> None:
        render(backend)

    return run


def main() -> None:
    st.set_page_config(
        page_title="MGIP Analytics",
        page_icon=":material/insights:",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    st.markdown(CSS, unsafe_allow_html=True)
    try:
        backend = get_backend()
        window = backend.window()
    except Exception as exc:  # any startup failure (DB down, config, credentials): no details shown
        logging.getLogger(__name__).error("backend unavailable: %s", type(exc).__name__)
        st.error(
            "The analytics backend is unavailable. Start PostgreSQL (docker compose up -d), "
            "run `mgip transform`, then reload this page."
        )
        st.caption(type(exc).__name__)
        st.stop()
    pages = {
        "Overview": [
            st.Page(
                _page(overview.render, backend),
                title="Executive Overview",
                icon=":material/dashboard:",
                url_path="overview",
                default=True,
            )
        ],
        "AI": [
            st.Page(
                _page(analyst.render, backend),
                title="AI Business Analyst",
                icon=":material/forum:",
                url_path="analyst",
            )
        ],
        "Explore": [
            st.Page(
                _page(kpi_explorer.render, backend),
                title="KPI Explorer",
                icon=":material/menu_book:",
                url_path="kpis",
            ),
            st.Page(
                _page(customers.render, backend),
                title="Customer Intelligence",
                icon=":material/groups:",
                url_path="customers",
            ),
            st.Page(
                _page(sellers.render, backend),
                title="Seller Performance & Risk",
                icon=":material/storefront:",
                url_path="sellers",
            ),
            st.Page(
                _page(operations.render, backend),
                title="Operations & Fulfilment",
                icon=":material/local_shipping:",
                url_path="operations",
            ),
        ],
    }
    if backend.insights_enabled():  # Phase 9E: only with ANALYST_INSIGHTS (off by default)
        pages["AI"].append(
            st.Page(
                _page(summary.render, backend),
                title="Business Performance Summary",
                icon=":material/summarize:",
                url_path="summary",
            )
        )
    nav = st.navigation(pages)
    with st.sidebar:
        st.markdown("**MGIP** · Marketplace Growth & Intelligence Platform")
        st.caption(f"Data {window.window_start} to {window.data_end} (exclusive).")
        st.caption("All data is synthetic, generated for a portfolio project.")
    nav.run()


main()
