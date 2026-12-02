"""Gemini gateway (Phase 7H provider preparation): the official ``google-genai`` SDK.

Same contract as :class:`~mgip.agent.llm.anthropic.AnthropicGateway`. One structured-output request
per attempt, validated by the base gateway; no tools, no function calling, no SQL:

* ``client.models.generate_content(model=..., contents=<question>, config={...})`` with
  ``system_instruction`` (stable + per-request context), ``response_mime_type="application/json"``,
  ``response_json_schema`` (the Pydantic schema's JSON Schema), ``max_output_tokens``, and a
  ``thinking_config`` mapped from the request effort (or none, ``GEMINI_THINKING=omit``). **Not**
  sent: temperature, top_p, top_k, tools, safety overrides.
* The SDK's own retries are disabled (``HttpRetryOptions(attempts=1)``); the base gateway retries
  once, bounded and with jitter. The timeout is ``LLM_TIMEOUT_SECONDS`` (sent in milliseconds).
* Usage: ``prompt_token_count`` includes cached tokens and ``thoughts_token_count`` is reported
  apart from ``candidates_token_count``. They map to uncached input = prompt - cached,
  cache read = cached, output = candidates + thoughts (thinking is billed as output).
* Finish reasons: ``MAX_TOKENS`` -> malformed (truncated); safety-type reasons or a blocked prompt
  -> refusal; anything without usable JSON -> malformed.
* The API key comes only from Settings (``GEMINI_API_KEY``, ``SecretStr``). It is passed to the
  client explicitly, never logged, never put in a prompt and never included in an error.

Verified offline only: the request and response shapes are exercised through the real SDK with a
mock HTTP transport (tests/unit/agent/test_llm_providers.py). Whether a given Gemini model honours
the JSON schema and the thinking level is known only after the first approved live request.
"""

from __future__ import annotations

import json
from typing import Any

from mgip.agent.errors import ErrorCode
from mgip.agent.llm.base import LlmGateway, LlmRequest, RetryPolicy, T, TokenUsage
from mgip.agent.llm.errors import LlmError
from mgip.config.settings import Settings, get_settings

MAX_OUTPUT_TOKENS = 4096  # same per-request cap as the Anthropic gateway (thinking included)
THINKING_LEVEL = {"low": "LOW", "medium": "MEDIUM", "high": "HIGH"}
REFUSAL_REASONS = frozenset(
    {
        "SAFETY",
        "RECITATION",
        "BLOCKLIST",
        "PROHIBITED_CONTENT",
        "SPII",
        "MODEL_ARMOR",
        "LANGUAGE",
        "IMAGE_SAFETY",
        "JAILBREAK",
    }
)
HTTP_TIMEOUT = frozenset({408, 504})
HTTP_RATE = 429
HTTP_AUTH = frozenset({401, 403})
HTTP_BAD_REQUEST = frozenset({400, 404, 409, 422})
SERVER_ERROR = 500


def _names(exc: BaseException) -> set[str]:
    return {c.__name__ for c in type(exc).__mro__}


def map_sdk_error(exc: Exception) -> LlmError:  # noqa: PLR0911 (one return per error class)
    """SDK / transport exception -> stable gateway error. Details carry the type and code only."""
    name = type(exc).__name__
    names = _names(exc)
    if "APIError" in names:  # google.genai.errors.APIError, ClientError, ServerError
        code = getattr(exc, "code", None)
        status = str(getattr(exc, "status", "") or "")
        detail = f"{name} {code}"
        if code in HTTP_TIMEOUT:
            return LlmError(ErrorCode.E_LLM_TIMEOUT, detail)
        if code == HTTP_RATE or status == "RESOURCE_EXHAUSTED":
            return LlmError(ErrorCode.E_LLM_RATE, detail)
        if code in HTTP_AUTH or status in ("UNAUTHENTICATED", "PERMISSION_DENIED"):
            return LlmError(ErrorCode.E_LLM_AUTH, detail)
        if isinstance(code, int) and code >= SERVER_ERROR:
            return LlmError(ErrorCode.E_LLM_UNAVAILABLE, detail)
        if _invalid_key(exc):  # Gemini reports a bad key as 400 INVALID_ARGUMENT
            return LlmError(ErrorCode.E_LLM_AUTH, detail)
        return LlmError(ErrorCode.E_LLM_CONFIG, detail)
    if "TimeoutException" in names or isinstance(exc, TimeoutError):
        return LlmError(ErrorCode.E_LLM_TIMEOUT, name)
    if names & {"ConnectError", "NetworkError", "TransportError", "RemoteProtocolError"}:
        return LlmError(ErrorCode.E_LLM_UNAVAILABLE, name)
    return LlmError(ErrorCode.E_LLM_UNAVAILABLE, name)


def _invalid_key(exc: Exception) -> bool:
    """A 400 caused by the API key. Only the structured reason is read; the text is never kept."""
    details = getattr(exc, "details", None)
    try:
        blob = json.dumps(details, default=str)
    except (TypeError, ValueError):
        return False
    return "API_KEY_INVALID" in blob or "API key not valid" in blob


def _value(x: Any) -> str:
    """Enum or string -> its name ('STOP', 'MAX_TOKENS', ...)."""
    if x is None:
        return ""
    return str(getattr(x, "value", x)).upper()


def usage_from(meta: Any) -> TokenUsage:
    if meta is None:
        return TokenUsage()
    prompt = int(getattr(meta, "prompt_token_count", 0) or 0)
    cached = int(getattr(meta, "cached_content_token_count", 0) or 0)
    candidates = int(getattr(meta, "candidates_token_count", 0) or 0)
    thoughts = int(getattr(meta, "thoughts_token_count", 0) or 0)
    return TokenUsage(
        input_tokens=max(0, prompt - cached),
        output_tokens=candidates + thoughts,
        cache_read_input_tokens=cached,
        cache_creation_input_tokens=0,  # implicit caching has no write charge
    )


class GeminiGateway(LlmGateway):
    provider = "gemini"

    def __init__(
        self,
        settings: Settings | None = None,
        *,
        client: Any = None,
        retry: RetryPolicy | None = None,
        http_client: Any = None,  # tests only: an httpx.Client with a mock transport
    ) -> None:
        settings = settings or get_settings()
        super().__init__(retry or RetryPolicy(max_retries=settings.llm_max_retries))
        self.model = settings.llm_model
        self.thinking = settings.gemini_thinking
        if client is None:
            settings.require_llm_credentials()
            from google import genai  # noqa: PLC0415 (optional SDK, loaded on demand)
            from google.genai import types  # noqa: PLC0415

            key = settings.gemini_api_key
            http_options = types.HttpOptions(
                timeout=int(settings.llm_timeout_seconds * 1000),  # milliseconds
                retry_options=types.HttpRetryOptions(attempts=1),  # the base gateway retries
                httpx_client=http_client,  # None in production; a mock transport in tests
            )
            client = genai.Client(
                api_key=key.get_secret_value() if key else None, http_options=http_options
            )
        self._client = client

    def __repr__(self) -> str:  # never expose the client (it holds the key)
        return f"GeminiGateway(model={self.model!r})"

    def build_config(self, request: LlmRequest, schema: type[T]) -> Any:
        """A typed ``GenerateContentConfig``: the SDK's own models validate every field name and
        value locally (a misspelt field or an unknown thinking level fails here, offline, instead
        of at the API). The SDK sends ``thinkingConfig`` with its Python field names
        (``thinking_level``); that is the SDK's own serialisation."""
        from google.genai import types  # noqa: PLC0415 (optional SDK, loaded on demand)

        system = request.system_stable
        if request.system_dynamic:
            system = f"{system}\n\n{request.system_dynamic}"
        thinking = None
        if self.thinking == "level":
            thinking = types.ThinkingConfig(thinking_level=THINKING_LEVEL[request.effort])
        return types.GenerateContentConfig(
            system_instruction=system,
            max_output_tokens=MAX_OUTPUT_TOKENS,
            response_mime_type="application/json",
            response_json_schema=schema.model_json_schema(),
            candidate_count=1,
            thinking_config=thinking,
        )

    def _call(self, request: LlmRequest, schema: type[T]) -> tuple[object, TokenUsage, str | None]:
        try:
            response = self._client.models.generate_content(
                model=self.model,
                contents=request.user,
                config=self.build_config(request, schema),
            )
        except LlmError:
            raise
        except Exception as exc:
            raise map_sdk_error(exc) from None
        req_id = getattr(response, "response_id", None)
        usage = usage_from(getattr(response, "usage_metadata", None))
        feedback = getattr(response, "prompt_feedback", None)
        blocked = _value(getattr(feedback, "block_reason", None))
        if blocked and blocked != "BLOCKED_REASON_UNSPECIFIED":
            raise LlmError(
                ErrorCode.E_LLM_REFUSAL, f"category={blocked}", provider_request_id=req_id
            )
        candidates = getattr(response, "candidates", None) or []
        if not candidates:
            raise LlmError(ErrorCode.E_LLM_SCHEMA, "no candidates", provider_request_id=req_id)
        finish = _value(getattr(candidates[0], "finish_reason", None))
        if finish in REFUSAL_REASONS:
            raise LlmError(
                ErrorCode.E_LLM_REFUSAL, f"category={finish}", provider_request_id=req_id
            )
        if finish == "MAX_TOKENS":
            raise LlmError(
                ErrorCode.E_LLM_SCHEMA, "output truncated (max_tokens)", provider_request_id=req_id
            )
        text = _answer_text(candidates[0])
        if not text:
            raise LlmError(
                ErrorCode.E_LLM_SCHEMA, "no structured output", provider_request_id=req_id
            )
        try:
            parsed = json.loads(text)
        except json.JSONDecodeError:
            raise LlmError(
                ErrorCode.E_LLM_SCHEMA, "output is not JSON", provider_request_id=req_id
            ) from None
        if not isinstance(parsed, dict):
            raise LlmError(
                ErrorCode.E_LLM_SCHEMA, "output is not a JSON object", provider_request_id=req_id
            )
        return parsed, usage, req_id  # the base gateway validates it strictly against the schema


def _answer_text(candidate: Any) -> str:
    """The candidate's answer text, excluding any thought parts."""
    content = getattr(candidate, "content", None)
    parts = getattr(content, "parts", None) or []
    out = [p.text for p in parts if getattr(p, "text", None) and not getattr(p, "thought", False)]
    return "".join(out).strip()
