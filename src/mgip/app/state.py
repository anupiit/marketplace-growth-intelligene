"""Session state of the MGIP app (Phase 7F).

* The backend is one shared object per server process (``st.cache_resource``). It holds the engine
  wiring and an in-memory cache of aggregate template results, never credentials in session state
  or user questions. Tests inject a fake backend through ``st.session_state["backend"]``.
* Per user session, only the last analyst response and UI choices are kept. There is no
  conversation memory and nothing is persisted.
"""

from __future__ import annotations

from typing import Any

import streamlit as st

from mgip.app.services.backend import Backend, live_backend

BACKEND_KEY = "backend"
LAST_RESPONSE = "analyst_last_response"


@st.cache_resource(show_spinner="Connecting to the analytics backend...")
def _shared_backend() -> Backend:
    return live_backend()


def get_backend() -> Backend:
    injected = st.session_state.get(BACKEND_KEY)
    if injected is not None:
        return injected  # type: ignore[no-any-return]
    return _shared_backend()


def remember(key: str, value: Any) -> None:
    st.session_state[key] = value


def recall(key: str, default: Any = None) -> Any:
    return st.session_state.get(key, default)
