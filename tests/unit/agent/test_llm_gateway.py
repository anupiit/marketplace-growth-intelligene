"""Phase 7E LLM gateway: offline only (fake client / fake gateway). No network, no key, no cost."""

from __future__ import annotations

import inspect
import random
from types import SimpleNamespace
from typing import Any

import anthropic
import httpx2
import pytest
from anthropic.resources.messages import Messages
from pydantic import SecretStr

from mgip.agent.errors import ErrorCode
from mgip.agent.llm import get_gateway
from mgip.agent.llm.anthropic import AnthropicGateway, map_sdk_error
from mgip.agent.llm.base import LlmRequest, RetryPolicy
from mgip.agent.llm.errors import LlmError
from mgip.agent.llm.fake import FakeGateway
from mgip.agent.llm.schemas import IntentProposal, NarrativeDraft
from mgip.config.settings import get_settings
from mgip.exceptions import ConfigError

REQ = LlmRequest("intent", "stable system", "dynamic", "<question>q</question>", "low")
SECRET = "sk-ant-test-0123456789abcdefghij"
_HTTP = httpx2.Request("POST", "https://api.anthropic.com/v1/messages")


def status_error(cls: type[anthropic.APIStatusError], code: int) -> anthropic.APIStatusError:
    resp = httpx2.Response(code, request=_HTTP, headers={"request-id": "req_test"})
    return cls("provider message", response=resp, body=None)


class FakeClient:
    """Stands in for anthropic.Anthropic: records kwargs, returns or raises scripted items."""

    def __init__(self, *items: Any) -> None:
        self.items = list(items)
        self.kwargs: list[dict[str, Any]] = []
        self.messages = SimpleNamespace(parse=self._parse)

    def _parse(self, **kwargs: Any) -> Any:
        self.kwargs.append(kwargs)
        item = self.items.pop(0)
        if isinstance(item, Exception):
            raise item
        return item


def message(parsed: Any, stop: str = "end_turn", category: str | None = None) -> Any:
    usage = SimpleNamespace(input_tokens=120, output_tokens=30, cache_read_input_tokens=100,
                            cache_creation_input_tokens=0)  # fmt: skip
    return SimpleNamespace(parsed_output=parsed, stop_reason=stop, usage=usage, _request_id="req_ok",
                           stop_details=SimpleNamespace(category=category))  # fmt: skip


def gateway(
    client: FakeClient, retries: int = 2, sleeps: list[float] | None = None
) -> AnthropicGateway:
    settings = get_settings().model_copy(update={"anthropic_api_key": SecretStr(SECRET)})
    policy = RetryPolicy(max_retries=retries, sleep=(sleeps.append if sleeps is not None else lambda _s: None),
                         rng=random.Random(7))  # noqa: S311  # fmt: skip
    return AnthropicGateway(settings, client=client, retry=policy)


GOOD = IntentProposal(intent="kpi_value", kpi="gmv")


# ------------------------------------------------------------------ request shape
def test_request_uses_structured_output_effort_and_cache_and_no_unsupported_params() -> None:
    client = FakeClient(message(GOOD))
    res = gateway(client).decide(REQ, IntentProposal)
    assert res.parsed == GOOD and res.attempts == 1 and res.provider_request_id == "req_ok"
    assert res.usage.cache_read_input_tokens == 100 and res.model == get_settings().llm_model
    kw = client.kwargs[0]
    assert kw["output_format"] is IntentProposal and kw["output_config"] == {"effort": "low"}
    assert kw["model"] == get_settings().llm_model and kw["max_tokens"] <= 16000
    assert kw["system"][0]["cache_control"] == {"type": "ephemeral"}
    assert kw["messages"] == [{"role": "user", "content": "<question>q</question>"}]
    for forbidden in ("temperature", "top_p", "top_k", "tools", "tool_choice", "thinking"):
        assert forbidden not in kw
    assert SECRET not in repr(kw) and SECRET not in repr(gateway(FakeClient()))


def test_the_sdk_parse_method_really_has_no_temperature_parameter() -> None:
    params = inspect.signature(Messages.parse).parameters
    assert "temperature" not in params and {"output_format", "output_config", "system"} <= set(
        params
    )


# ------------------------------------------------------------------ error mapping and retries
@pytest.mark.parametrize(
    ("exc", "code", "retryable"),
    [
        (anthropic.APITimeoutError(request=_HTTP), ErrorCode.E_LLM_TIMEOUT, True),
        (anthropic.APIConnectionError(request=_HTTP), ErrorCode.E_LLM_UNAVAILABLE, True),
        (status_error(anthropic.RateLimitError, 429), ErrorCode.E_LLM_RATE, True),
        (status_error(anthropic.InternalServerError, 500), ErrorCode.E_LLM_UNAVAILABLE, True),
        (status_error(anthropic.APIStatusError, 529), ErrorCode.E_LLM_UNAVAILABLE, True),
        (status_error(anthropic.AuthenticationError, 401), ErrorCode.E_LLM_AUTH, False),
        (status_error(anthropic.PermissionDeniedError, 403), ErrorCode.E_LLM_AUTH, False),
        (status_error(anthropic.BadRequestError, 400), ErrorCode.E_LLM_CONFIG, False),
        (status_error(anthropic.NotFoundError, 404), ErrorCode.E_LLM_CONFIG, False),
    ],
)
def test_sdk_errors_map_to_stable_codes(exc: Exception, code: ErrorCode, retryable: bool) -> None:
    err = map_sdk_error(exc)
    assert err.code is code and err.retryable is retryable
    assert "provider message" not in err.detail  # provider text is never copied


def test_retryable_errors_are_retried_with_bounded_jittered_backoff() -> None:
    sleeps: list[float] = []
    client = FakeClient(anthropic.APITimeoutError(request=_HTTP), status_error(anthropic.RateLimitError, 429),
                        message(GOOD))  # fmt: skip
    res = gateway(client, retries=2, sleeps=sleeps).decide(REQ, IntentProposal)
    assert res.attempts == 3 and len(sleeps) == 2
    assert 0 <= sleeps[0] <= 0.5 and 0 <= sleeps[1] <= 1.0  # full jitter under 0.5 * 2^(n-1)


def test_retries_are_bounded() -> None:
    client = FakeClient(*[anthropic.APIConnectionError(request=_HTTP)] * 5)
    with pytest.raises(LlmError) as info:
        gateway(client, retries=2).decide(REQ, IntentProposal)
    assert info.value.code is ErrorCode.E_LLM_UNAVAILABLE and len(client.kwargs) == 3


@pytest.mark.parametrize(
    "cls,code", [(anthropic.AuthenticationError, 401), (anthropic.BadRequestError, 400)]
)
def test_permanent_errors_are_not_retried(cls: type[anthropic.APIStatusError], code: int) -> None:
    client = FakeClient(status_error(cls, code), message(GOOD))
    with pytest.raises(LlmError):
        gateway(client).decide(REQ, IntentProposal)
    assert len(client.kwargs) == 1


def test_refusal_is_not_retried_and_truncation_counts_as_malformed() -> None:
    client = FakeClient(message(None, "refusal", "cyber"), message(GOOD))
    with pytest.raises(LlmError) as info:
        gateway(client).decide(REQ, IntentProposal)
    assert info.value.code is ErrorCode.E_LLM_REFUSAL and "cyber" in info.value.detail
    assert len(client.kwargs) == 1
    client = FakeClient(message(None, "max_tokens"), message(GOOD))
    assert gateway(client).decide(REQ, IntentProposal).attempts == 2


def test_malformed_output_is_retried_once_only() -> None:
    client = FakeClient(message(None), message(None), message(GOOD))
    with pytest.raises(LlmError) as info:
        gateway(client).decide(REQ, IntentProposal)
    assert info.value.code is ErrorCode.E_LLM_SCHEMA and len(client.kwargs) == 2


# ------------------------------------------------------------------ strict validation
@pytest.mark.parametrize(
    "raw",
    [
        {"intent": "kpi_value", "kpi": "gmv", "sql": "SELECT * FROM core.orders"},  # unknown field
        {"intent": "run_sql", "kpi": "gmv"},  # not an intent
        {"intent": "ranking", "breakdown": "customer_id"},  # not a breakdown
        {"intent": "kpi_value", "kpi": "x" * 81},  # too long
        {"kpi": "gmv"},  # missing intent
    ],
)
def test_invalid_structured_output_is_rejected(raw: dict[str, Any]) -> None:
    fake = FakeGateway({"intent": [raw, raw]})
    with pytest.raises(LlmError) as info:
        fake.decide(REQ, IntentProposal)
    assert info.value.code is ErrorCode.E_LLM_SCHEMA


def test_narrative_schema_bounds() -> None:
    fake = FakeGateway({"narrate": [{"direct_answer": "x" * 601}] * 2})
    with pytest.raises(LlmError):
        fake.decide(LlmRequest("narrate", "s", "", "u", "medium"), NarrativeDraft)


def test_fake_gateway_is_deterministic_and_records_calls() -> None:
    outs = []
    for _ in range(2):
        fake = FakeGateway({"intent": [{"intent": "kpi_value", "kpi": "aov"}]})
        outs.append(fake.decide(REQ, IntentProposal).parsed)
        assert [c.purpose for c in fake.calls] == ["intent"] and fake.calls[
            0
        ].schema == "IntentProposal"
    assert outs[0] == outs[1]
    with pytest.raises(AssertionError):
        FakeGateway().decide(REQ, IntentProposal)  # nothing scripted: never a silent default


def test_missing_credentials_and_unknown_providers_fail_closed() -> None:
    settings = get_settings().model_copy(
        update={"anthropic_api_key": None, "llm_provider": "anthropic"}
    )
    with pytest.raises(ConfigError):
        get_gateway(settings)
    with pytest.raises(LlmError) as info:
        get_gateway(settings.model_copy(update={"llm_provider": "openai"}))
    assert info.value.code is ErrorCode.E_LLM_CONFIG
