"""Typed application settings loaded from environment variables and `.env`.

All configuration flows through :func:`get_settings`. Secrets are ``SecretStr`` so they
are masked in reprs and logs. LLM credentials are validated lazily via
:meth:`Settings.require_llm_credentials`, so the data pipeline runs without any API key.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field, SecretStr, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict
from sqlalchemy.engine import URL

from mgip.exceptions import ConfigError

PROJECT_ROOT = Path(__file__).resolve().parents[3]

DbRole = Literal["app", "bi", "agent"]
LlmProvider = Literal["anthropic", "gemini", "openai", "ollama"]
GeminiThinking = Literal["level", "omit"]


class Settings(BaseSettings):
    """Validated runtime configuration."""

    model_config = SettingsConfigDict(
        env_file=PROJECT_ROOT / ".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # application
    app_env: Literal["dev", "test", "prod"] = "dev"
    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"] = "INFO"
    log_format: Literal["text", "json"] = "text"

    # PostgreSQL
    postgres_host: str = "localhost"
    postgres_port: int = Field(default=5432, ge=1, le=65535)
    postgres_db: str = "marketplace"
    postgres_test_db: str = "marketplace_test"

    mgip_app_user: str = "mgip_app"
    mgip_app_password: SecretStr
    mgip_bi_user: str = "mgip_bi"
    mgip_bi_password: SecretStr
    mgip_agent_user: str = "mgip_agent"
    mgip_agent_password: SecretStr

    # data generation
    data_profile: Literal["dev", "full"] = "dev"
    random_seed: int = 42

    # LLM
    llm_provider: LlmProvider = "anthropic"
    llm_model: str = "claude-sonnet-5-5"
    llm_temperature: float = Field(default=0.0, ge=0.0, le=2.0)
    llm_timeout_seconds: int = Field(default=60, gt=0)
    llm_max_retries: int = Field(default=2, ge=0)
    anthropic_api_key: SecretStr | None = None
    gemini_api_key: SecretStr | None = None
    # Gemini thinking control: "level" sends thinking_level (LOW/MEDIUM/HIGH from the request's
    # effort); "omit" sends no thinking config (model default), for models without levels.
    gemini_thinking: GeminiThinking = "level"
    openai_api_key: SecretStr | None = None
    ollama_base_url: str = "http://localhost:11434"

    # agent guardrails
    agent_allowed_schemas: str = "mart"
    agent_max_rows: int = Field(default=1000, gt=0, le=50_000)
    agent_statement_timeout_ms: int = Field(default=15_000, gt=0)
    agent_max_sql_retries: int = Field(default=2, ge=0, le=5)
    agent_max_result_bytes: int = Field(default=5_000_000, ge=10_000, le=100_000_000)
    # Phase 9B: rule-based insights after an answered question (no LLM, no extra query). Off by
    # default; when off the analyst graph is exactly the Phase 7 graph.
    analyst_insights: bool = False

    @field_validator("anthropic_api_key", "gemini_api_key", "openai_api_key", mode="before")
    @classmethod
    def _blank_to_none(cls, value: object) -> object:
        """Treat empty strings from `.env` as 'not set'."""
        if isinstance(value, str) and not value.strip():
            return None
        return value

    # ------------------------------------------------------------------ derived values
    @property
    def project_root(self) -> Path:
        return PROJECT_ROOT

    @property
    def allowed_schemas(self) -> frozenset[str]:
        return frozenset(
            s.strip().lower() for s in self.agent_allowed_schemas.split(",") if s.strip()
        )

    def database_url(self, role: DbRole = "app", database: str | None = None) -> URL:
        """Build a SQLAlchemy URL for a database role (password safely escaped)."""
        users: dict[DbRole, tuple[str, SecretStr]] = {
            "app": (self.mgip_app_user, self.mgip_app_password),
            "bi": (self.mgip_bi_user, self.mgip_bi_password),
            "agent": (self.mgip_agent_user, self.mgip_agent_password),
        }
        username, password = users[role]
        return URL.create(
            drivername="postgresql+psycopg",
            username=username,
            password=password.get_secret_value(),
            host=self.postgres_host,
            port=self.postgres_port,
            database=database or self.postgres_db,
        )

    def require_llm_credentials(self) -> None:
        """Raise ConfigError if the selected LLM provider lacks credentials."""
        required = {
            "anthropic": ("ANTHROPIC_API_KEY", self.anthropic_api_key),
            "gemini": ("GEMINI_API_KEY", self.gemini_api_key),
            "openai": ("OPENAI_API_KEY", self.openai_api_key),
        }
        if self.llm_provider in required:
            env_name, value = required[self.llm_provider]
            if value is None:
                raise ConfigError(
                    f"LLM_PROVIDER={self.llm_provider} requires {env_name} to be set in .env"
                )


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return the process-wide settings instance, wrapping validation errors."""
    try:
        return Settings()  # values come from env
    except Exception as exc:  # pydantic.ValidationError, plus .env read errors
        raise ConfigError(f"Invalid configuration. Check your .env file.\n{exc}") from exc
