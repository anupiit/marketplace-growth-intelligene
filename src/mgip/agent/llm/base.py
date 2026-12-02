"""Provider-independent LLM gateway interface (Phase 7E).

Graph nodes depend only on :class:`LlmGateway`. A gateway turns (system, user, schema) into a
validated Pydantic object or raises :class:`~mgip.agent.llm.errors.LlmError`. It knows nothing about
KPIs, SQL or the database. Retries are bounded, use exponential backoff with full jitter, and apply
only to retryable errors (timeouts, rate limits, unavailability, one malformed output).
"""

from __future__ import annotations

import random
import time
from abc import ABC, abstractmethod
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Generic, Literal, TypeVar

from pydantic import BaseModel, ValidationError

from mgip.agent.errors import ErrorCode
from mgip.agent.llm.errors import LlmError

T = TypeVar("T", bound=BaseModel)
Effort = Literal["low", "medium", "high"]


@dataclass(frozen=True)
class TokenUsage:
    input_tokens: int = 0
    output_tokens: int = 0
    cache_read_input_tokens: int = 0
    cache_creation_input_tokens: int = 0


@dataclass(frozen=True)
class LlmRequest:
    purpose: str  # e.g. "intent", "narrate" (audit label)
    system_stable: str  # identical for every request (cacheable)
    system_dynamic: str  # per-request context
    user: str
    effort: Effort


@dataclass(frozen=True)
class LlmResult(Generic[T]):
    parsed: T
    provider: str
    model: str
    usage: TokenUsage
    latency_ms: int
    attempts: int
    provider_request_id: str | None = None


@dataclass
class RetryPolicy:
    max_retries: int = 2  # retries after the first attempt (total attempts = max_retries + 1)
    base_delay_s: float = 0.5
    max_delay_s: float = 8.0
    sleep: Callable[[float], None] = field(default=time.sleep)
    rng: random.Random = field(default_factory=random.Random)

    def delay(self, attempt: int) -> float:
        """Full-jitter exponential backoff for retry number ``attempt`` (1-based)."""
        cap = min(self.max_delay_s, self.base_delay_s * (2 ** (attempt - 1)))
        return self.rng.uniform(0, cap)


class LlmGateway(ABC):
    provider: str
    model: str

    def __init__(self, retry: RetryPolicy | None = None) -> None:
        self.retry = retry or RetryPolicy()

    @abstractmethod
    def _call(self, request: LlmRequest, schema: type[T]) -> tuple[object, TokenUsage, str | None]:
        """One provider call -> (raw structured output, usage, request id). Raises LlmError."""

    def decide(self, request: LlmRequest, schema: type[T]) -> LlmResult[T]:
        """Validated structured output, with bounded retries for retryable errors only."""
        started = time.perf_counter()
        attempt = 0
        schema_failures = 0
        while True:
            attempt += 1
            try:
                raw, usage, req_id = self._call(request, schema)
                parsed = self._validate(raw, schema)
                return LlmResult(
                    parsed=parsed,
                    provider=self.provider,
                    model=self.model,
                    usage=usage,
                    latency_ms=int((time.perf_counter() - started) * 1000),
                    attempts=attempt,
                    provider_request_id=req_id,
                )
            except LlmError as exc:
                if exc.code is ErrorCode.E_LLM_SCHEMA:
                    schema_failures += 1
                retry_allowed = exc.retryable and attempt <= self.retry.max_retries
                if exc.code is ErrorCode.E_LLM_SCHEMA and schema_failures > 1:
                    retry_allowed = False  # a malformed output is retried once only
                if not retry_allowed:
                    raise
                self.retry.sleep(self.retry.delay(attempt))

    @staticmethod
    def _validate(raw: object, schema: type[T]) -> T:
        """Strict re-validation of whatever the provider returned (never trusted as typed)."""
        try:
            if isinstance(raw, BaseModel):
                raw = raw.model_dump()
            return schema.model_validate(raw)
        except ValidationError as exc:
            raise LlmError(
                ErrorCode.E_LLM_SCHEMA, f"{schema.__name__}: {exc.error_count()} validation errors"
            ) from exc
