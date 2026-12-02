"""Anthropic gateway (Phase 7E): the official ``anthropic`` SDK, structured outputs only.

* ``client.messages.parse(..., output_format=Schema)`` returns a validated Pydantic object, which
  the base gateway validates again.
* The SDK's own retries are disabled (``max_retries=0``). Retries happen once, in
  :class:`~mgip.agent.llm.base.LlmGateway`, bounded and with jitter, so they never compound.
* Sent: model, max_tokens, system, messages, output_format and ``output_config.effort``. **Not**
  sent: ``temperature`` / ``top_p`` / ``top_k`` (the installed SDK's ``messages.parse`` has no such
  parameters, and current models reject them), tools and ``tool_choice``.
* The stable system block carries ``cache_control`` so it can be prompt-cached across requests.
* The API key comes only from Settings (``.env`` / environment, ``SecretStr``). It is passed to the
  client and never logged, put in a prompt or included in an error.
"""

from __future__ import annotations

import json
from typing import Any

import anthropic
from pydantic import ValidationError

from mgip.agent.errors import ErrorCode
from mgip.agent.llm.base import LlmGateway, LlmRequest, RetryPolicy, T, TokenUsage
from mgip.agent.llm.errors import LlmError
from mgip.config.settings import Settings, get_settings

MAX_OUTPUT_TOKENS = 4096  # structured outputs here are small; non-streaming stays well below 16K
SERVER_ERROR = 500


def map_sdk_error(exc: Exception) -> LlmError:  # noqa: PLR0911 (one return per error class)
    """Typed SDK exception -> stable gateway error. Details carry the type and status only."""
    req_id = (
        getattr(getattr(exc, "response", None), "headers", {}).get("request-id")
        if hasattr(exc, "response")
        else None
    )
    name = type(exc).__name__
    if isinstance(exc, anthropic.APITimeoutError):  # subclass of APIConnectionError: check first
        return LlmError(ErrorCode.E_LLM_TIMEOUT, name, provider_request_id=req_id)
    if isinstance(exc, anthropic.APIConnectionError):
        return LlmError(ErrorCode.E_LLM_UNAVAILABLE, name, provider_request_id=req_id)
    if isinstance(exc, anthropic.RateLimitError):
        return LlmError(ErrorCode.E_LLM_RATE, name, provider_request_id=req_id)
    if isinstance(exc, (anthropic.AuthenticationError, anthropic.PermissionDeniedError)):
        return LlmError(ErrorCode.E_LLM_AUTH, name, provider_request_id=req_id)
    if isinstance(exc, (anthropic.BadRequestError, anthropic.NotFoundError)):
        return LlmError(ErrorCode.E_LLM_CONFIG, name, provider_request_id=req_id)
    if isinstance(exc, anthropic.APIStatusError):
        code = (
            ErrorCode.E_LLM_UNAVAILABLE
            if exc.status_code >= SERVER_ERROR
            else ErrorCode.E_LLM_CONFIG
        )
        return LlmError(code, f"{name} {exc.status_code}", provider_request_id=req_id)
    return LlmError(ErrorCode.E_LLM_UNAVAILABLE, name)


class AnthropicGateway(LlmGateway):
    provider = "anthropic"

    def __init__(
        self,
        settings: Settings | None = None,
        *,
        client: Any = None,
        retry: RetryPolicy | None = None,
    ) -> None:
        settings = settings or get_settings()
        super().__init__(retry or RetryPolicy(max_retries=settings.llm_max_retries))
        self.model = settings.llm_model
        if client is None:
            settings.require_llm_credentials()
            key = settings.anthropic_api_key
            client = anthropic.Anthropic(
                api_key=key.get_secret_value() if key else None,
                timeout=float(settings.llm_timeout_seconds),
                max_retries=0,
            )
        self._client = client

    def __repr__(self) -> str:  # never expose the client (it holds the key)
        return f"AnthropicGateway(model={self.model!r})"

    def _call(self, request: LlmRequest, schema: type[T]) -> tuple[object, TokenUsage, str | None]:
        system: list[dict[str, Any]] = [
            {"type": "text", "text": request.system_stable, "cache_control": {"type": "ephemeral"}}
        ]
        if request.system_dynamic:
            system.append({"type": "text", "text": request.system_dynamic})
        try:
            response = self._client.messages.parse(
                model=self.model,
                max_tokens=MAX_OUTPUT_TOKENS,
                system=system,
                messages=[{"role": "user", "content": request.user}],
                output_format=schema,
                output_config={"effort": request.effort},
            )
        except anthropic.APIError as exc:
            raise map_sdk_error(exc) from None
        except (ValidationError, json.JSONDecodeError, ValueError) as exc:
            raise LlmError(ErrorCode.E_LLM_SCHEMA, type(exc).__name__) from None
        req_id = getattr(response, "_request_id", None)
        usage = _usage(getattr(response, "usage", None))
        stop = getattr(response, "stop_reason", None)
        if stop == "refusal":
            details = getattr(response, "stop_details", None)
            category = getattr(details, "category", None)
            raise LlmError(
                ErrorCode.E_LLM_REFUSAL, f"category={category}", provider_request_id=req_id
            )
        if stop == "max_tokens":
            raise LlmError(
                ErrorCode.E_LLM_SCHEMA, "output truncated (max_tokens)", provider_request_id=req_id
            )
        parsed = getattr(response, "parsed_output", None)
        if parsed is None:
            raise LlmError(
                ErrorCode.E_LLM_SCHEMA, "no structured output", provider_request_id=req_id
            )
        return parsed, usage, req_id


def _usage(u: Any) -> TokenUsage:
    if u is None:
        return TokenUsage()
    return TokenUsage(
        input_tokens=int(getattr(u, "input_tokens", 0) or 0),
        output_tokens=int(getattr(u, "output_tokens", 0) or 0),
        cache_read_input_tokens=int(getattr(u, "cache_read_input_tokens", 0) or 0),
        cache_creation_input_tokens=int(getattr(u, "cache_creation_input_tokens", 0) or 0),
    )
