"""Metered gateway for the evaluation (Phase 7H).

:class:`MeteredGateway` wraps the gateway the analyst would use (the fake one offline, the
configured provider live) without changing it:

* the production retry policy and validation run unchanged (the base ``decide``);
* **before each provider attempt** the cost ledger checks the attempt's worst case and stops the run
  if a limit would be crossed (live only);
* each attempt's prompt size, estimated tokens, reported usage, latency and error code are recorded;
* the model must equal the pinned model; a different one is refused, never substituted.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from typing import Any

from mgip.agent.errors import ErrorCode
from mgip.agent.llm.base import LlmGateway, LlmRequest, LlmResult, T, TokenUsage
from mgip.agent.llm.errors import LlmError
from mgip.eval.cost import CostLedger, Reservation, estimate_input_tokens


@dataclass
class Attempt:
    purpose: str
    prompt_chars: int
    est_input_tokens: int
    ok: bool
    error: str | None
    usage: TokenUsage
    latency_ms: int
    charged_usd: str | None = None


@dataclass
class CaseMeter:
    """Everything the gateway saw for one question."""

    attempts: list[Attempt] = field(default_factory=list)
    calls: int = 0  # decisions requested; attempts beyond this are retries
    intent: Any = None  # the validated IntentProposal the model returned (None if it failed)
    drafts: list[Any] = field(default_factory=list)  # validated NarrativeDrafts


class MeteredGateway(LlmGateway):
    def __init__(
        self,
        inner: LlmGateway,
        *,
        pinned_model: str,
        ledger: CostLedger | None = None,
        overhead_tokens: int = 300,
        max_output_tokens: int = 4096,
        skip_purposes: frozenset[str] = frozenset(),
    ) -> None:
        super().__init__(inner.retry)  # the production retry policy, unchanged
        if ledger is not None and inner.model != pinned_model:
            raise ValueError(
                f"configured model {inner.model!r} differs from the pinned evaluation model "
                f"{pinned_model!r}; refusing to run (no silent model switch)"
            )
        self.inner = inner
        self.provider = inner.provider
        self.model = inner.model
        self.ledger = ledger
        self.overhead = overhead_tokens
        self.max_output = max_output_tokens
        self.skip = skip_purposes  # e.g. {"narrate"} for an intent-only stage: never sent
        self.meter = CaseMeter()

    def start_case(self) -> CaseMeter:
        self.meter = CaseMeter()
        return self.meter

    def decide(self, request: LlmRequest, schema: type[T]) -> LlmResult[T]:
        if request.purpose not in self.skip:
            self.meter.calls += 1
        res = super().decide(request, schema)
        if request.purpose == "intent":
            self.meter.intent = res.parsed
        elif request.purpose == "narrate":
            self.meter.drafts.append(res.parsed)
        return res

    def _call(self, request: LlmRequest, schema: type[T]) -> tuple[object, TokenUsage, str | None]:
        chars = (
            len(request.system_stable)
            + len(request.system_dynamic)
            + len(request.user)
            + len(json.dumps(schema.model_json_schema()))
        )
        est = estimate_input_tokens(chars, self.overhead)
        if request.purpose in self.skip:  # not sent, not charged; the analyst falls back
            raise LlmError(ErrorCode.E_LLM_CONFIG, f"{request.purpose} skipped in this stage")
        # reserve the worst case BEFORE sending (raises BudgetExceeded: nothing is sent)
        res = self.ledger.reserve(est, self.max_output) if self.ledger is not None else None
        started = time.perf_counter()
        try:
            raw, usage, req_id = self.inner._call(request, schema)
        except LlmError as exc:
            # no usage is reported for a failed attempt: it stays charged at its worst case
            self._record(
                request.purpose,
                chars=chars,
                est=est,
                started=started,
                usage=None,
                code=exc.code,
                reservation=res,
            )
            raise
        self._record(
            request.purpose,
            chars=chars,
            est=est,
            started=started,
            usage=usage,
            code=None,
            reservation=res,
        )
        return raw, usage, req_id

    def _record(
        self,
        purpose: str,
        *,
        chars: int,
        est: int,
        started: float,
        usage: TokenUsage | None,
        code: ErrorCode | None,
        reservation: Reservation | None,
    ) -> None:
        latency = int((time.perf_counter() - started) * 1000)
        charged = None
        if self.ledger is not None and reservation is not None:
            charged = str(self.ledger.settle(reservation, usage))
        self.meter.attempts.append(
            Attempt(
                purpose=purpose,
                prompt_chars=chars,
                est_input_tokens=est,
                ok=usage is not None,
                error=str(code) if code else None,
                usage=usage or TokenUsage(),
                latency_ms=latency,
                charged_usd=charged,
            )
        )
