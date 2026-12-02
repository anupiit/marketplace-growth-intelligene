"""LLM gateway errors (Phase 7E): stable codes, retryable or permanent, never carrying secrets."""

from __future__ import annotations

from mgip.agent.errors import AgentError, ErrorCode

RETRYABLE = frozenset(
    {
        ErrorCode.E_LLM_TIMEOUT,
        ErrorCode.E_LLM_RATE,
        ErrorCode.E_LLM_UNAVAILABLE,
        ErrorCode.E_LLM_SCHEMA,
    }
)


class LlmError(AgentError):
    """A provider failure. ``retryable`` is decided by the code, never by the caller."""

    def __init__(
        self, code: ErrorCode, detail: str = "", *, provider_request_id: str | None = None
    ) -> None:
        super().__init__(code, detail)
        self.provider_request_id = provider_request_id

    @property
    def retryable(self) -> bool:
        return self.code in RETRYABLE
