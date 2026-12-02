"""Provider contract tests (Phase 7H): Claude and Gemini through their REAL official SDKs, offline.

Every request goes through the real SDK client and stops at a mock HTTP transport, so no byte
leaves the machine and no key is needed (a dummy string is used). The suite proves, for each
provider, that:
- the request carries the schema, the system prompt and the output cap, with no sampling
  parameters and no tools;
- usage maps to the ledger's semantics (uncached input, cache reads, output including thinking);
- every failure maps to a stable error code without leaking provider text;
- the SDK never retries on its own (the base gateway's bounded policy is the only retry);
- the key never appears in a repr or an error;
- the full analyst graph produces a verified answer through each gateway.
"""

from __future__ import annotations

import json
import subprocess
import sys
from collections.abc import Callable
from typing import Any

import pytest
from pydantic import SecretStr

from mgip.agent.errors import ErrorCode
from mgip.agent.graph.workflow import Analyst
from mgip.agent.llm import PROVIDERS, get_gateway, provider_status
from mgip.agent.llm.base import LlmGateway, LlmRequest, RetryPolicy
from mgip.agent.llm.errors import LlmError
from mgip.agent.llm.schemas import IntentProposal, NarrativeDraft
from mgip.config.settings import Settings, get_settings
from mgip.exceptions import ConfigError
from tests.unit.agent.analysis_fixtures import layer
from tests.unit.app.fakes import WINDOW, FakeRunner

httpx = pytest.importorskip("httpx")
httpx2 = pytest.importorskip("httpx2")
anthropic = pytest.importorskip("anthropic")
pytest.importorskip("google.genai")

DUMMY_KEY = "dummy-offline-key-0000"  # never a real credential; the transport is mocked
REQ = LlmRequest("intent", "STABLE RULES", "CONTEXT", "<question>q</question>", "low")
GOOD = {"intent": "kpi_value", "kpi": "gmv"}
Handler = Callable[[Any], Any]


def settings(provider: str) -> Settings:
    model = {"anthropic": "claude-sonnet-5-5", "gemini": "gemini-offline-test"}[provider]
    key = {f"{provider}_api_key": SecretStr(DUMMY_KEY)}
    return get_settings().model_copy(update={"llm_provider": provider, "llm_model": model, **key})


# ---------------------------------------------------------------------------- provider adapters
def a_ok(
    payload: dict[str, Any], usage: dict[str, int] | None = None, stop: str = "end_turn"
) -> Any:
    return httpx2.Response(
        200,
        json={
            "id": "msg_test",
            "type": "message",
            "role": "assistant",
            "model": "claude-sonnet-5-5",
            "content": [{"type": "text", "text": json.dumps(payload)}],
            "stop_reason": stop,
            "stop_sequence": None,
            "usage": usage or {"input_tokens": 10, "output_tokens": 5},
        },
    )


def a_err(status: int, etype: str) -> Any:
    return httpx2.Response(
        status, json={"type": "error", "error": {"type": etype, "message": "provider text"}}
    )


def g_ok(payload: Any, usage: dict[str, int] | None = None, finish: str = "STOP") -> Any:
    text = payload if isinstance(payload, str) else json.dumps(payload)
    return httpx.Response(
        200,
        json={
            "candidates": [
                {
                    "content": {
                        "role": "model",
                        "parts": [{"text": "private reasoning", "thought": True}, {"text": text}],
                    },
                    "finishReason": finish,
                }
            ],
            "usageMetadata": usage or {"promptTokenCount": 10, "candidatesTokenCount": 5},
            "responseId": "resp_test",
        },
    )


def g_err(status: int, gstatus: str, details: list[dict[str, Any]] | None = None) -> Any:
    err: dict[str, Any] = {"code": status, "message": "provider text", "status": gstatus}
    if details:
        err["details"] = details
    return httpx.Response(status, json={"error": err})


def gateway(provider: str, handler: Handler, retries: int = 0) -> tuple[LlmGateway, list[Any]]:
    seen: list[Any] = []

    def record(req: Any) -> Any:
        seen.append(req)
        return handler(req)

    retry = RetryPolicy(max_retries=retries, sleep=lambda _s: None)
    s = settings(provider)
    if provider == "anthropic":
        from mgip.agent.llm.anthropic import AnthropicGateway  # noqa: PLC0415

        client = anthropic.Anthropic(
            api_key=DUMMY_KEY,
            max_retries=0,
            timeout=float(s.llm_timeout_seconds),
            http_client=httpx2.Client(transport=httpx2.MockTransport(record)),
        )
        return AnthropicGateway(s, client=client, retry=retry), seen
    from mgip.agent.llm.gemini import GeminiGateway  # noqa: PLC0415

    gw = GeminiGateway(
        s, retry=retry, http_client=httpx.Client(transport=httpx.MockTransport(record))
    )
    return gw, seen


def body(req: Any) -> dict[str, Any]:
    out: dict[str, Any] = json.loads(req.content)
    return out


PROVIDER_IDS = ["anthropic", "gemini"]


# ---------------------------------------------------------------------------- request shape
@pytest.mark.parametrize("provider", PROVIDER_IDS)
def test_request_carries_schema_system_and_cap_without_sampling_or_tools(provider: str) -> None:
    ok = a_ok if provider == "anthropic" else g_ok
    gw, seen = gateway(provider, lambda _r: ok(GOOD))
    res = gw.decide(REQ, IntentProposal)
    assert res.parsed.kpi == "gmv" and res.provider == provider
    (req,) = seen
    b = body(req)
    flat = json.dumps(b)
    for banned in ("temperature", "top_p", "top_k", "topP", "topK", '"tools"', "toolConfig"):
        assert banned not in flat, banned
    assert "STABLE RULES" in flat and "CONTEXT" in flat and "<question>q</question>" in flat
    if provider == "anthropic":
        assert b["model"] == "claude-sonnet-5-5" and b["max_tokens"] == 4096
        assert b["output_config"]["effort"] == "low"
        assert b["output_config"]["format"]["type"] == "json_schema"
        assert b["system"][0]["cache_control"] == {"type": "ephemeral"}
        assert req.headers["authorization"] == f"Bearer {DUMMY_KEY}"  # SDK 2.x key header
        assert req.headers["x-stainless-retry-count"] == "0"
    else:
        cfg = b["generationConfig"]
        assert req.url.path.endswith("/models/gemini-offline-test:generateContent")
        assert cfg["maxOutputTokens"] == 4096
        assert cfg["responseMimeType"] == "application/json"
        assert cfg["responseJsonSchema"] == IntentProposal.model_json_schema()
        assert cfg["thinkingConfig"] == {"thinking_level": "LOW"}
        assert cfg["candidateCount"] == 1
        assert req.headers["x-goog-api-key"] == DUMMY_KEY


def test_gemini_thinking_can_be_left_to_the_model_default() -> None:
    from mgip.agent.llm.gemini import GeminiGateway  # noqa: PLC0415

    seen: list[Any] = []
    s = settings("gemini").model_copy(update={"gemini_thinking": "omit"})
    gw = GeminiGateway(
        s,
        retry=RetryPolicy(max_retries=0),
        http_client=httpx.Client(
            transport=httpx.MockTransport(lambda r: seen.append(r) or g_ok(GOOD))
        ),
    )
    gw.decide(REQ, IntentProposal)
    assert "thinkingConfig" not in body(seen[0])["generationConfig"]


# ---------------------------------------------------------------------------- usage semantics
def test_anthropic_usage_is_taken_as_reported() -> None:
    usage = {
        "input_tokens": 120,
        "output_tokens": 900,
        "cache_read_input_tokens": 2000,
        "cache_creation_input_tokens": 300,
    }
    gw, _ = gateway("anthropic", lambda _r: a_ok(GOOD, usage))
    u = gw.decide(REQ, IntentProposal).usage
    assert (
        u.input_tokens,
        u.output_tokens,
        u.cache_read_input_tokens,
        u.cache_creation_input_tokens,
    ) == (120, 900, 2000, 300)


def test_gemini_usage_maps_cached_and_thinking_tokens_to_the_ledger_semantics() -> None:
    usage = {
        "promptTokenCount": 3000,
        "cachedContentTokenCount": 1000,
        "candidatesTokenCount": 40,
        "thoughtsTokenCount": 700,
    }
    gw, _ = gateway("gemini", lambda _r: g_ok(GOOD, usage))
    u = gw.decide(REQ, IntentProposal).usage
    assert u.input_tokens == 2000  # prompt includes cached tokens: uncached = 3000 - 1000
    assert u.cache_read_input_tokens == 1000
    assert u.output_tokens == 740  # candidates + thoughts (thinking billed as output)
    assert u.cache_creation_input_tokens == 0


def test_gemini_ignores_thought_parts_when_reading_the_answer() -> None:
    gw, _ = gateway("gemini", lambda _r: g_ok(GOOD))  # the response includes a thought part
    assert gw.decide(REQ, IntentProposal).parsed.intent == "kpi_value"


# ---------------------------------------------------------------------------- error mapping
ANTHROPIC_ERRORS = [
    (lambda _r: a_err(429, "rate_limit_error"), ErrorCode.E_LLM_RATE),
    (lambda _r: a_err(401, "authentication_error"), ErrorCode.E_LLM_AUTH),
    (lambda _r: a_err(403, "permission_error"), ErrorCode.E_LLM_AUTH),
    (lambda _r: a_err(400, "invalid_request_error"), ErrorCode.E_LLM_CONFIG),
    (lambda _r: a_err(404, "not_found_error"), ErrorCode.E_LLM_CONFIG),
    (lambda _r: a_err(529, "overloaded_error"), ErrorCode.E_LLM_UNAVAILABLE),
    (lambda _r: a_err(500, "api_error"), ErrorCode.E_LLM_UNAVAILABLE),
    (lambda _r: a_ok(GOOD, stop="max_tokens"), ErrorCode.E_LLM_SCHEMA),
    (lambda _r: a_ok({"intent": "not_an_intent"}), ErrorCode.E_LLM_SCHEMA),
]
GEMINI_ERRORS = [
    (lambda _r: g_err(429, "RESOURCE_EXHAUSTED"), ErrorCode.E_LLM_RATE),
    (
        lambda _r: g_err(400, "INVALID_ARGUMENT", [{"@type": "x", "reason": "API_KEY_INVALID"}]),
        ErrorCode.E_LLM_AUTH,
    ),
    (lambda _r: g_err(401, "UNAUTHENTICATED"), ErrorCode.E_LLM_AUTH),
    (lambda _r: g_err(403, "PERMISSION_DENIED"), ErrorCode.E_LLM_AUTH),
    (lambda _r: g_err(400, "INVALID_ARGUMENT"), ErrorCode.E_LLM_CONFIG),
    (lambda _r: g_err(404, "NOT_FOUND"), ErrorCode.E_LLM_CONFIG),
    (lambda _r: g_err(503, "UNAVAILABLE"), ErrorCode.E_LLM_UNAVAILABLE),
    (lambda _r: g_err(504, "DEADLINE_EXCEEDED"), ErrorCode.E_LLM_TIMEOUT),
    (lambda _r: g_ok(GOOD, finish="MAX_TOKENS"), ErrorCode.E_LLM_SCHEMA),
    (lambda _r: g_ok(GOOD, finish="SAFETY"), ErrorCode.E_LLM_REFUSAL),
    (lambda _r: g_ok(GOOD, finish="PROHIBITED_CONTENT"), ErrorCode.E_LLM_REFUSAL),
    (
        lambda _r: httpx.Response(200, json={"promptFeedback": {"blockReason": "SAFETY"}}),
        ErrorCode.E_LLM_REFUSAL,
    ),
    (lambda _r: httpx.Response(200, json={"candidates": []}), ErrorCode.E_LLM_SCHEMA),
    (lambda _r: g_ok("not json at all"), ErrorCode.E_LLM_SCHEMA),
    (lambda _r: g_ok("[1, 2]"), ErrorCode.E_LLM_SCHEMA),
    (lambda _r: g_ok({"intent": "not_an_intent"}), ErrorCode.E_LLM_SCHEMA),
]


def _raise(exc_factory: Callable[[Any], Exception]) -> Handler:
    def h(req: Any) -> Any:
        raise exc_factory(req)

    return h


ANTHROPIC_ERRORS += [
    (_raise(lambda r: httpx2.ReadTimeout("t", request=r)), ErrorCode.E_LLM_TIMEOUT),
    (_raise(lambda r: httpx2.ConnectError("c", request=r)), ErrorCode.E_LLM_UNAVAILABLE),
]
GEMINI_ERRORS += [
    (_raise(lambda r: httpx.ReadTimeout("t", request=r)), ErrorCode.E_LLM_TIMEOUT),
    (_raise(lambda r: httpx.ConnectError("c", request=r)), ErrorCode.E_LLM_UNAVAILABLE),
]
CASES = [("anthropic", h, c) for h, c in ANTHROPIC_ERRORS] + [
    ("gemini", h, c) for h, c in GEMINI_ERRORS
]


@pytest.mark.parametrize(("provider", "handler", "code"), CASES)
def test_every_failure_maps_to_a_stable_code_without_provider_text(
    provider: str, handler: Handler, code: ErrorCode
) -> None:
    gw, seen = gateway(provider, handler)
    with pytest.raises(LlmError) as exc:
        gw.decide(REQ, IntentProposal)
    assert exc.value.code is code
    assert "provider text" not in str(exc.value) and DUMMY_KEY not in str(exc.value)
    assert len(seen) == 1  # the SDK made exactly one HTTP request: no hidden SDK retries


@pytest.mark.parametrize("provider", PROVIDER_IDS)
def test_only_the_base_policy_retries_and_it_is_bounded(provider: str) -> None:
    err = (
        (lambda _r: a_err(503, "overloaded_error"))
        if provider == "anthropic"
        else (lambda _r: g_err(503, "UNAVAILABLE"))
    )
    gw, seen = gateway(provider, err, retries=2)
    with pytest.raises(LlmError):
        gw.decide(REQ, IntentProposal)
    assert len(seen) == 3


@pytest.mark.parametrize("provider", PROVIDER_IDS)
def test_malformed_output_is_retried_once_then_fails(provider: str) -> None:
    bad = (
        (lambda _r: a_ok({"intent": "x"}))
        if provider == "anthropic"
        else (lambda _r: g_ok({"intent": "x"}))
    )
    gw, seen = gateway(provider, bad, retries=2)
    with pytest.raises(LlmError) as exc:
        gw.decide(REQ, IntentProposal)
    assert exc.value.code is ErrorCode.E_LLM_SCHEMA
    assert len(seen) == 2


@pytest.mark.parametrize("provider", PROVIDER_IDS)
def test_the_key_never_appears_in_repr(provider: str) -> None:
    gw, _ = gateway(provider, lambda _r: None)
    assert DUMMY_KEY not in repr(gw) and provider[:6].lower() in repr(gw).lower()


# ---------------------------------------------------------------------------- whole analyst
@pytest.mark.parametrize("provider", PROVIDER_IDS)
def test_the_analyst_answers_and_verifies_through_each_provider(provider: str) -> None:
    proposal = {
        "intent": "kpi_value",
        "kpi": "gmv",
        "period": {"start": "2025-01-01", "end": "2025-12-31"},
    }

    def respond(req: Any) -> Any:
        b = body(req)
        is_intent = "IntentProposal" in json.dumps(b) or "unsupported_reason" in json.dumps(b)
        if is_intent:
            payload: dict[str, Any] = proposal
        else:  # narration: cite the first evidence id it was given, no numbers
            text = json.dumps(b)
            start = text.index("ev_")
            ev = text[start : text.index('\\"', start)]
            payload = NarrativeDraft(
                direct_answer=f"{{{{{ev}.metric}}}} for {{{{{ev}.period}}}}: {{{{{ev}}}}}.",
                caveat_ids=_caveats(text),
            ).model_dump()
        return (a_ok if provider == "anthropic" else g_ok)(payload)

    gw, seen = gateway(provider, respond)
    analyst = Analyst(layer=layer(), gateway=gw, runner=FakeRunner(), dataset=lambda: WINDOW)
    r = analyst.ask("What was GMV in 2025?")
    assert r.outcome == "answered" and r.answer is not None
    assert r.answer.verification.ok and not r.used_fallback  # the model's wording was verified
    assert len(seen) == 2


def _caveats(text: str) -> list[str]:
    marker = '\\"caveat_ids\\": ['
    i = text.index(marker) + len(marker)
    raw = text[i : text.index("]", i)]
    return [c.strip().strip('\\"') for c in raw.split(",") if c.strip()]


# ---------------------------------------------------------------------------- factory
def test_registry_lists_exactly_the_implemented_providers() -> None:
    assert set(PROVIDERS) == {"anthropic", "gemini"}
    assert PROVIDERS["gemini"].key_env == "GEMINI_API_KEY"


@pytest.mark.parametrize("provider", PROVIDER_IDS)
def test_missing_key_is_a_config_error_before_any_sdk_work(provider: str) -> None:
    s = settings(provider).model_copy(update={f"{provider}_api_key": None})
    ok, why = provider_status(s)
    assert not ok and PROVIDERS[provider].key_env in why
    with pytest.raises(ConfigError, match=PROVIDERS[provider].key_env):
        get_gateway(s)


@pytest.mark.parametrize(
    ("provider", "model"), [("anthropic", "gemini-x"), ("gemini", "claude-sonnet-5-5")]
)
def test_a_model_of_the_other_provider_is_refused(provider: str, model: str) -> None:
    s = settings(provider).model_copy(update={"llm_model": model})
    ok, why = provider_status(s)
    assert not ok and "is not a" in why
    with pytest.raises(LlmError) as exc:
        get_gateway(s)
    assert exc.value.code is ErrorCode.E_LLM_CONFIG and "no request was sent" in str(exc.value)


@pytest.mark.parametrize("provider", ["openai", "ollama"])
def test_reserved_providers_have_no_gateway(provider: str) -> None:
    s = get_settings().model_copy(update={"llm_provider": provider})
    assert provider_status(s)[0] is False
    with pytest.raises(LlmError) as exc:
        get_gateway(s)
    assert exc.value.code is ErrorCode.E_LLM_CONFIG


def test_missing_gemini_sdk_is_reported_as_an_install_hint(monkeypatch: pytest.MonkeyPatch) -> None:
    import importlib  # noqa: PLC0415

    real = importlib.import_module

    def fake_import(name: str, *a: Any, **k: Any) -> Any:
        if name == "mgip.agent.llm.gemini":
            raise ImportError("No module named 'google'")
        return real(name, *a, **k)

    monkeypatch.setattr(importlib, "import_module", fake_import)
    with pytest.raises(LlmError) as exc:
        get_gateway(settings("gemini"))
    assert exc.value.code is ErrorCode.E_LLM_CONFIG and ".[gemini]" in str(exc.value)


@pytest.mark.parametrize("provider", PROVIDER_IDS)
def test_factory_builds_the_gateway_without_sending_anything(provider: str) -> None:
    gw = get_gateway(settings(provider))
    assert gw.provider == provider and DUMMY_KEY not in repr(gw)
    assert provider_status(settings(provider))[0] is True


@pytest.mark.parametrize("provider", PROVIDER_IDS)
def test_no_key_means_no_sdk_import(provider: str) -> None:
    sdk = PROVIDERS[provider].sdk_module
    code = "\n".join(
        [
            "import sys",
            "from mgip.config.settings import get_settings",
            "from mgip.agent.llm import get_gateway",
            "from mgip.exceptions import ConfigError",
            f"s = get_settings().model_copy(update={{'llm_provider': {provider!r}, {provider + '_api_key'!r}: None}})",
            "try:",
            "    get_gateway(s)",
            "except ConfigError:",
            "    pass",
            f"print({sdk!r} in sys.modules)",
        ]
    )
    out = subprocess.run(  # noqa: S603 (fixed interpreter and code)
        [sys.executable, "-c", code], capture_output=True, text=True, check=True
    )
    assert out.stdout.strip() == "False"


def test_audit_scrubber_redacts_google_style_keys() -> None:
    from mgip.agent.audit import scrub  # noqa: PLC0415

    fake_key = "AIza" + "x" * 35  # built at runtime: the shape of a Google key, not a key
    assert fake_key not in json.dumps(scrub({"detail": f"failed with {fake_key} attached"}))
    assert scrub({"h": "x-goog-api-key: anything"})["h"] == "[REDACTED]"
    assert scrub({"d": f"Bearer {DUMMY_KEY}"})["d"] == "[REDACTED]"
