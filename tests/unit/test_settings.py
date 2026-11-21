from __future__ import annotations

import pytest

from mgip.config.settings import Settings
from mgip.exceptions import ConfigError

REQUIRED = {
    "MGIP_APP_PASSWORD": "app-secret",
    "MGIP_BI_PASSWORD": "bi-secret",
    "MGIP_AGENT_PASSWORD": "agent-secret",
}


@pytest.fixture
def env(monkeypatch: pytest.MonkeyPatch) -> pytest.MonkeyPatch:
    for key, value in REQUIRED.items():
        monkeypatch.setenv(key, value)
    for key in ("ANTHROPIC_API_KEY", "OPENAI_API_KEY", "LLM_PROVIDER", "AGENT_ALLOWED_SCHEMAS"):
        monkeypatch.delenv(key, raising=False)
    return monkeypatch


def make() -> Settings:
    return Settings(_env_file=None)  # type: ignore[call-arg]  # isolate from a local .env


def test_defaults_load(env: pytest.MonkeyPatch) -> None:
    s = make()
    assert s.postgres_db == "marketplace"
    assert s.allowed_schemas == frozenset({"mart"})


def test_missing_password_fails(env: pytest.MonkeyPatch) -> None:
    env.delenv("MGIP_AGENT_PASSWORD")
    with pytest.raises(ValueError, match="mgip_agent_password"):
        make()


def test_secrets_are_masked(env: pytest.MonkeyPatch) -> None:
    s = make()
    assert "app-secret" not in repr(s)
    assert "app-secret" not in str(s.database_url("app"))  # URL str masks password


def test_database_url_per_role_escapes_password(env: pytest.MonkeyPatch) -> None:
    env.setenv("MGIP_AGENT_PASSWORD", "p@ss:w/rd")
    url = make().database_url("agent")
    assert url.username == "mgip_agent"
    assert url.password == "p@ss:w/rd"
    assert url.drivername == "postgresql+psycopg"


def test_blank_api_key_is_none_and_required_for_agent(env: pytest.MonkeyPatch) -> None:
    env.setenv("ANTHROPIC_API_KEY", "")
    s = make()
    assert s.anthropic_api_key is None
    with pytest.raises(ConfigError, match="ANTHROPIC_API_KEY"):
        s.require_llm_credentials()


def test_ollama_needs_no_key(env: pytest.MonkeyPatch) -> None:
    env.setenv("LLM_PROVIDER", "ollama")
    make().require_llm_credentials()


def test_allowed_schemas_parsing(env: pytest.MonkeyPatch) -> None:
    env.setenv("AGENT_ALLOWED_SCHEMAS", " Mart , reporting,")
    assert make().allowed_schemas == frozenset({"mart", "reporting"})


def test_invalid_provider_rejected(env: pytest.MonkeyPatch) -> None:
    env.setenv("LLM_PROVIDER", "unknown")
    with pytest.raises(ValueError):
        make()
