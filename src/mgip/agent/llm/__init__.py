"""LLM gateway of the AI analyst (Phase 7E): provider-independent, structured outputs only.

The gateway knows nothing about KPIs, SQL or the database; it turns a prompt and a schema into a
validated object or a typed error.

Providers are registered in :data:`PROVIDERS`. Adding one means one gateway module implementing
:class:`~mgip.agent.llm.base.LlmGateway` (``_call``) plus one registry entry; nothing in the graph,
the verifier, the app or the evaluation changes. For each provider the factory:

1. checks the API key **before** importing the SDK (no import cost, no request, without a key);
2. checks that the model belongs to the provider (``claude-...`` for anthropic, ``gemini-...`` for
   gemini), so a provider switch can never silently send another provider's model id;
3. imports the official SDK lazily and reports a missing optional install as a configuration error.
"""

from __future__ import annotations

import importlib
from dataclasses import dataclass

from mgip.agent.errors import ErrorCode
from mgip.agent.llm.base import LlmGateway
from mgip.agent.llm.errors import LlmError
from mgip.config.settings import Settings, get_settings


@dataclass(frozen=True)
class ProviderSpec:
    name: str
    key_env: str  # the .env variable holding the API key
    model_prefix: str  # model ids of this provider start with this
    module: str  # gateway module, imported only when the provider is used
    gateway_class: str
    sdk_module: str  # the official SDK the gateway needs
    install_hint: str


PROVIDERS: dict[str, ProviderSpec] = {
    "anthropic": ProviderSpec(
        name="anthropic",
        key_env="ANTHROPIC_API_KEY",
        model_prefix="claude-",
        module="mgip.agent.llm.anthropic",
        gateway_class="AnthropicGateway",
        sdk_module="anthropic",
        install_hint='pip install -e "."  (anthropic is a core dependency)',
    ),
    "gemini": ProviderSpec(
        name="gemini",
        key_env="GEMINI_API_KEY",
        model_prefix="gemini-",
        module="mgip.agent.llm.gemini",
        gateway_class="GeminiGateway",
        sdk_module="google.genai",
        install_hint='pip install -e ".[gemini]"',
    ),
}


def provider_status(settings: Settings | None = None) -> tuple[bool, str]:
    """(ready, reason) for the configured provider, WITHOUT importing any SDK or sending anything.

    Used by the app to enable or disable plain-English questions.
    """
    settings = settings or get_settings()
    spec = PROVIDERS.get(settings.llm_provider)
    if spec is None:
        return False, (
            f"LLM_PROVIDER={settings.llm_provider} has no gateway "
            f"(implemented: {', '.join(sorted(PROVIDERS))})"
        )
    key = {"anthropic": settings.anthropic_api_key, "gemini": settings.gemini_api_key}[spec.name]
    if key is None:
        return False, f"No language model is configured (set {spec.key_env} in .env)"
    if not settings.llm_model.startswith(spec.model_prefix):
        return False, (
            f"LLM_MODEL={settings.llm_model} is not a {spec.name} model "
            f"(expected {spec.model_prefix}...)"
        )
    if importlib.util.find_spec(spec.sdk_module.split(".")[0]) is None:
        return False, f"The {spec.name} SDK is not installed ({spec.install_hint})"
    return True, f"{spec.name} {settings.llm_model}"


def get_gateway(settings: Settings | None = None) -> LlmGateway:
    """The configured provider's gateway (anthropic or gemini)."""
    settings = settings or get_settings()
    spec = PROVIDERS.get(settings.llm_provider)
    if spec is None:
        raise LlmError(
            ErrorCode.E_LLM_CONFIG,
            f"LLM_PROVIDER={settings.llm_provider} has no gateway "
            f"(implemented: {', '.join(sorted(PROVIDERS))})",
        )
    settings.require_llm_credentials()  # fail fast: the SDK import costs seconds (7G)
    if not settings.llm_model.startswith(spec.model_prefix):
        raise LlmError(
            ErrorCode.E_LLM_CONFIG,
            f"LLM_MODEL={settings.llm_model} is not a {spec.name} model "
            f"(expected {spec.model_prefix}...); no request was sent",
        )
    try:
        module = importlib.import_module(spec.module)
    except ImportError as exc:
        raise LlmError(
            ErrorCode.E_LLM_CONFIG, f"the {spec.name} SDK is not installed: {spec.install_hint}"
        ) from exc
    gateway: LlmGateway = getattr(module, spec.gateway_class)(settings)
    return gateway
