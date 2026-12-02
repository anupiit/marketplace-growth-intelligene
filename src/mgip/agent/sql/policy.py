"""The agent allowlist (config/agent_allowlist.yaml) and the validator policy derived from it."""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator
from sqlalchemy import Engine, text

from mgip.config.settings import PROJECT_ROOT
from mgip.exceptions import ConfigError

DEFAULT_PATH = PROJECT_ROOT / "config" / "agent_allowlist.yaml"
IDENTIFIER = re.compile(r"^[a-z_][a-z0-9_]{0,62}$")


class Limits(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    max_joins: int = Field(ge=0, le=20)
    max_nesting_depth: int = Field(ge=1, le=12)
    max_string_literal_chars: int = Field(ge=1, le=10_000)
    max_sql_chars: int = Field(ge=100, le=200_000)


class Allowlist(BaseModel):
    """Objects are either 'all' (whole object) or an explicit column list (column-level grant)."""

    model_config = ConfigDict(extra="forbid", frozen=True)
    version: int
    schema_: Literal["mart"] = Field(alias="schema")
    limits: Limits
    objects: dict[str, Literal["all"] | tuple[str, ...]]
    forbidden_columns: tuple[str, ...]

    @field_validator("objects")
    @classmethod
    def _identifiers(cls, v: dict[str, object]) -> dict[str, object]:
        for name, cols in v.items():
            if not IDENTIFIER.match(name):
                raise ValueError(f"invalid object name {name!r}")
            if cols != "all":
                if not isinstance(cols, tuple):
                    raise ValueError(f"{name}: columns must be a list or 'all'")
                bad = [c for c in cols if not IDENTIFIER.match(c)]
                if bad or not cols or len(set(cols)) != len(cols):
                    raise ValueError(f"{name}: invalid or duplicate columns {bad}")
        return v

    def column_objects(self) -> dict[str, tuple[str, ...]]:
        return {k: v for k, v in self.objects.items() if isinstance(v, tuple)}


def load_allowlist(path: Path = DEFAULT_PATH) -> Allowlist:
    try:
        raw = yaml.safe_load(path.read_text(encoding="utf-8"))
        allow = Allowlist.model_validate(raw)
    except (OSError, yaml.YAMLError, ValidationError) as exc:
        raise ConfigError(f"Invalid agent allowlist {path}: {exc}") from exc
    for name, cols in allow.column_objects().items():
        leaked = set(cols) & set(allow.forbidden_columns)
        if leaked:
            raise ConfigError(
                f"agent allowlist grants forbidden columns {sorted(leaked)} on {name}"
            )
    return allow


@dataclass(frozen=True)
class ValidatorPolicy:
    """What the validator accepts: mart objects -> allowed columns, plus structural limits."""

    tables: Mapping[str, frozenset[str]]
    limits: Limits
    schema: str = "mart"
    cte_reserved: frozenset[str] = field(default_factory=frozenset)

    def sqlglot_schema(self) -> dict[str, object]:
        # Types are irrelevant to the checks (names only); TEXT keeps sqlglot's schema happy.
        return {
            self.schema: {t: dict.fromkeys(sorted(cols), "TEXT") for t, cols in self.tables.items()}
        }


def policy_from_columns(allow: Allowlist, visible: Mapping[str, set[str]]) -> ValidatorPolicy:
    """Intersect the allowlist with the columns actually visible to the agent role."""
    tables: dict[str, frozenset[str]] = {}
    missing = []
    for name, cols in allow.objects.items():
        have = visible.get(name, set())
        if not have:
            missing.append(name)
            continue
        wanted = have if cols == "all" else set(cols)
        if not wanted <= have:
            missing.append(f"{name}{sorted(wanted - have)}")
            continue
        tables[name] = frozenset(wanted - set(allow.forbidden_columns))
    if missing:
        raise ConfigError(f"allowlisted objects/columns not visible to the agent role: {missing}")
    return ValidatorPolicy(tables=tables, limits=allow.limits)


def policy_from_database(agent_engine: Engine, allow: Allowlist | None = None) -> ValidatorPolicy:
    """Build the validator policy from what mgip_agent can REALLY see (information_schema shows only
    columns the connected role holds a privilege on), intersected with the allowlist."""
    allow = allow or load_allowlist()
    with agent_engine.connect() as conn:
        rows = conn.execute(
            text(
                "SELECT table_name, column_name FROM information_schema.columns "
                "WHERE table_schema = :s"
            ),
            {"s": allow.schema_},
        ).all()
    visible: dict[str, set[str]] = {}
    for table, column in rows:
        visible.setdefault(table, set()).add(column)
    return policy_from_columns(allow, visible)
