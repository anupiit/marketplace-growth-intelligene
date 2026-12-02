"""Shared UI pieces (Phase 7F): headers, KPI metrics, notes, disclaimers, pending panels, errors."""

from __future__ import annotations

from collections.abc import Callable, Iterable
from typing import TypeVar

import streamlit as st

from mgip.agent.errors import AgentError
from mgip.app.services.backend import Backend
from mgip.app.services.views import KpiCard, kpi_card

T = TypeVar("T")


def header(title: str, subtitle: str) -> None:
    st.title(title)
    st.markdown(f'<p class="mgip-subtle">{subtitle}</p>', unsafe_allow_html=True)


def disclaimer(text: str) -> None:
    st.markdown(
        f'<div class="mgip-disclaimer"><b>Synthetic data.</b> {_esc(text)}</div>',
        unsafe_allow_html=True,
    )


def _esc(text: str) -> str:
    return text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def metric(card: KpiCard, kpi_direction: str) -> None:
    delta = None
    if card.change is not None:
        delta = card.change + (f" ({card.change_pct})" if card.change_pct else "")
    st.metric(
        label=card.name,
        value=card.value,
        delta=delta,
        # the arrow colour follows the KPI's approved direction, never the sign alone
        delta_color="normal" if kpi_direction == "higher_is_better" else "inverse",
        help=f"{card.period}. Source: {card.template_id}. Evidence: {', '.join(card.evidence_ids)}",
        border=True,
    )


def show_kpi(
    backend: Backend,
    template_id: str,
    params: dict[str, str | int],
    previous: dict[str, str | int] | None = None,
) -> None:
    """Load a KPI value (and its change vs ``previous``) through 7C/7D and show it as a card."""
    disc = backend.layer.catalog.synthetic_data_disclaimer
    kpi = template_id.split(".", maxsplit=1)[0]

    def load() -> KpiCard:
        prev = backend.run(template_id, previous) if previous is not None else None
        return kpi_card(backend.run(template_id, params), prev, disc)

    card = guarded(load, backend.layer.definition(kpi).name)
    if card:
        metric(card, backend.layer.definition(kpi).direction)


def guarded(load: Callable[[], T], what: str) -> T | None:
    """Run a backend call; show only the fixed, safe user message on failure (never details)."""
    try:
        return load()
    except AgentError as exc:
        st.warning(f"{what}: {exc.user_message}")
        return None


def notes(lines: Iterable[str], caveats: Iterable[dict[str, str]]) -> None:
    lines, caveats = list(lines), list(caveats)
    if not lines and not caveats:
        return
    with st.expander("Notes and caveats"):
        for x in lines:
            st.markdown(f"- {x}")
        for c in caveats:
            st.markdown(f"- {c['text']}")


def pending(title: str, reason: str, views: Iterable[str], proposed: Iterable[str]) -> None:
    with st.container(border=True):
        st.markdown(f"**{title}**: not available yet")
        st.caption(reason)
        st.markdown(
            "Approved aggregate views exist ("
            + ", ".join(f"`mart.{v}`" for v in views)
            + "), but the analyst may read data only through approved query templates. Proposed "
            "templates, awaiting approval: " + ", ".join(f"`{p}`" for p in proposed) + "."
        )
