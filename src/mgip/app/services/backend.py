"""The UI's only door to data and the AI analyst (Phase 7F; cache expiry added in 7G).

The Streamlit pages never touch the database, SQL, credentials or KPI arithmetic. They call a
:class:`Backend`:

* ``run(template_id, params)``: one approved Phase 7C template. In the live backend this is
  ``runtime.build_analyst``'s runner: ``run_template`` as ``mgip_agent`` through the 7B validator
  and read-only executor. Results are cached in memory, keyed by template id and validated
  parameters (aggregate data only), and expire after ``CACHE_TTL_SECONDS`` so a new
  ``mgip transform`` is picked up without a restart.
* ``ask(question)``: the Phase 7E analyst with the configured LLM (unavailable without a key).
* ``ask_guided(proposal)``: the same 7E graph with the offline ``FakeGateway``. The structured
  proposal comes from the UI's dropdowns (or from a chosen Phase 9D follow-up, whose proposal was
  already validated into an approved plan), the wording is the verified 7D deterministic answer, and
  no LLM is called.

* ``summary(pair)`` (Phase 9E, only when ``ANALYST_INSIGHTS`` is enabled): the business performance
  summary, assembled from the same approved templates through ``run`` (so it shares the TTL cache).

Nothing here caches user questions, answers or credentials.
"""

from __future__ import annotations

import time
from collections import OrderedDict
from collections.abc import Callable, Mapping
from datetime import date
from typing import Any, Literal, Protocol

from mgip.agent.audit import AuditLog
from mgip.agent.errors import ErrorCode
from mgip.agent.graph.workflow import AgentResponse, Analyst, DatasetWindow
from mgip.agent.intel.model import PeriodPair
from mgip.agent.intel.summary import BusinessSummary, SummaryService
from mgip.agent.llm import get_gateway
from mgip.agent.llm.errors import LlmError
from mgip.agent.llm.fake import FakeGateway
from mgip.agent.llm.schemas import IntentProposal
from mgip.agent.semantic.catalog import SemanticLayer
from mgip.agent.semantic.service import TemplateResult
from mgip.exceptions import ConfigError

Style = Literal["concise", "detailed"]
OFFLINE_NOTE = "offline mode: deterministic wording, no language model"
CACHE_SIZE = 256
CACHE_TTL_SECONDS = 900.0  # results and the data window are re-read after 15 minutes

CacheKey = tuple[str, tuple[tuple[str, str], ...]]


class Backend(Protocol):
    layer: SemanticLayer

    def window(self) -> DatasetWindow: ...

    def run(self, template_id: str, params: Mapping[str, Any]) -> TemplateResult: ...

    def llm_status(self) -> tuple[bool, str]: ...

    def ask(self, question: str, style: Style = "concise") -> AgentResponse: ...

    def ask_guided(
        self, proposal: IntentProposal, style: Style = "concise", *, origin: str | None = None
    ) -> AgentResponse: ...

    def insights_enabled(self) -> bool: ...

    def summary(self, pair: PeriodPair) -> BusinessSummary: ...


def offline_gateway(proposal: IntentProposal) -> FakeGateway:
    """A one-question gateway: returns the UI's proposal; narration is 'unavailable' by design, so
    the graph composes the verified deterministic answer."""
    no_llm = LlmError(ErrorCode.E_LLM_CONFIG, OFFLINE_NOTE)
    return FakeGateway({"intent": [proposal], "narrate": [no_llm, no_llm, no_llm]})


class AnalystBackend:
    """Backend over an existing analyst wiring (runner + dataset) from ``runtime.build_analyst``."""

    def __init__(
        self,
        base: Analyst,
        *,
        live_gateway_factory: Any = get_gateway,
        ttl_seconds: float = CACHE_TTL_SECONDS,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.base = base
        self.layer = base.layer
        self._cache: OrderedDict[CacheKey, tuple[float, TemplateResult]] = OrderedDict()
        self._window: tuple[float, DatasetWindow] | None = None
        self._live: Analyst | None = None
        self._live_error: str | None = None
        self._factory = live_gateway_factory
        self._ttl = ttl_seconds
        self._clock = clock

    # ------------------------------------------------------------------ data
    def window(self) -> DatasetWindow:
        now = self._clock()
        if self._window is None or now - self._window[0] > self._ttl:
            self._window = (now, self.base.dataset())
        return self._window[1]

    def run(self, template_id: str, params: Mapping[str, Any]) -> TemplateResult:
        key: CacheKey = (template_id, tuple(sorted((k, repr(v)) for k, v in params.items())))
        now = self._clock()
        hit = self._cache.get(key)
        if hit is not None and now - hit[0] <= self._ttl:
            self._cache.move_to_end(key)
            return hit[1]
        result = self.base.runner(template_id, dict(params))
        self._cache[key] = (now, result)
        self._cache.move_to_end(key)
        while len(self._cache) > CACHE_SIZE:
            self._cache.popitem(last=False)
        return result

    # ------------------------------------------------------------------ analyst
    def _analyst(self, gateway: Any) -> Analyst:
        return Analyst(
            layer=self.layer,
            gateway=gateway,
            runner=self.run,
            dataset=self.window,
            audit=self.base.audit,
            insights=self.base.insights,  # Phase 9B: the base analyst's switch (off by default)
            followups=self.base.followups,  # Phase 9D: same switch
        )

    def llm_status(self) -> tuple[bool, str]:
        if self._live is None and self._live_error is None:
            try:
                self._live = self._analyst(self._factory())
            except (ConfigError, LlmError) as exc:
                # the ConfigError names the missing variable (ANTHROPIC_API_KEY or
                # GEMINI_API_KEY); it never contains a value
                self._live_error = (
                    f"No language model is configured ({exc}). "
                    "Use the guided question, which runs the same verified pipeline offline."
                    if isinstance(exc, ConfigError)
                    else exc.user_message
                )
        if self._live is not None:
            gw = self._live.gateway
            return True, f"Language model: {gw.provider} {gw.model}"
        return False, self._live_error or "Language model unavailable."

    def ask(self, question: str, style: Style = "concise") -> AgentResponse:
        ok, why = self.llm_status()
        if not ok or self._live is None:
            raise LlmError(ErrorCode.E_LLM_CONFIG, why)
        return self._live.ask(question, style)

    def ask_guided(
        self, proposal: IntentProposal, style: Style = "concise", *, origin: str | None = None
    ) -> AgentResponse:
        """``origin`` (e.g. ``follow_up:<id>``) is only recorded in the audit log."""
        return self._analyst(offline_gateway(proposal)).ask(_describe(proposal), style,
                                                            origin=origin)  # fmt: skip

    # ------------------------------------------------------------------ Phase 9E
    def insights_enabled(self) -> bool:
        """The existing ANALYST_INSIGHTS switch, as wired into the base analyst (off by default)."""
        return self.base.insights is not None

    def summary(self, pair: PeriodPair) -> BusinessSummary:
        """Run on demand only. Raises SummaryPeriodError for an incomplete or invalid period."""
        w = self.window()
        window = (date.fromisoformat(w.window_start), date.fromisoformat(w.data_end))
        return SummaryService(self.layer).build(pair, self.run, window)


def _describe(proposal: IntentProposal) -> str:
    """A short, deterministic question text for the audit hash (the proposal is structured)."""
    return f"guided:{proposal.model_dump_json(exclude_none=True)}"


def live_backend() -> AnalystBackend:
    """The real backend: 7E runtime wiring (mgip_agent, 7B executor) with offline-safe defaults."""
    from mgip.agent.graph.runtime import build_analyst  # noqa: PLC0415 (opens the DB engine lazily)

    no_llm = LlmError(ErrorCode.E_LLM_CONFIG, OFFLINE_NOTE)
    base = build_analyst(gateway=FakeGateway({"intent": [no_llm]}), audit=AuditLog())
    return AnalystBackend(base)
