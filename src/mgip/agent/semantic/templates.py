"""Approved, parameterised KPI query templates (Phase 7C).

Templates live in ``config/agent_query_templates/<kpi>.yaml``: fixed SQL over approved mart views
with ``:name`` placeholders. A template has no business logic of its own beyond re-aggregating the
approved additive components (SUM(numerator) / SUM(denominator)); integration tests prove every
template equals ``v_kpi_summary`` and the approved monthly views exactly.

Parameters are validated against a closed registry (type, range, closed value sets), then bound
into the parsed SQL tree as typed literals: no string concatenation. The rendered SQL is then passed
through the Phase 7B validator (``validate_sql``) and executor like any other agent query, so the
database privileges, the allowlist and every runtime limit apply to templates too.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import date, datetime
from pathlib import Path
from typing import Literal

import sqlglot
import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator
from sqlglot import exp

from mgip.agent.errors import AgentError, ErrorCode
from mgip.config.settings import PROJECT_ROOT
from mgip.exceptions import ConfigError

DEFAULT_TEMPLATES_DIR = PROJECT_ROOT / "config" / "agent_query_templates"
DIALECT = "postgres"

ParamKind = Literal["date", "month", "int", "enum", "slug"]
SLUG = re.compile(r"^[a-z0-9_]{1,64}$")


@dataclass(frozen=True)
class ParamSpec:
    name: str
    kind: ParamKind
    description: str
    default: object = None
    minimum: int | None = None
    maximum: int | None = None
    choices: tuple[str, ...] = ()


# The closed parameter registry. A template may only use these names.
PARAMS: dict[str, ParamSpec] = {
    p.name: p
    for p in (
        ParamSpec(
            "period_start", "date", "first day of the period (inclusive); default: full history"
        ),
        ParamSpec(
            "period_end", "date", "last day of the period (inclusive); default: full history"
        ),
        ParamSpec("month_from", "month", "first month (first day of the month, inclusive)"),
        ParamSpec("month_to", "month", "last month (first day of the month, inclusive)"),
        ParamSpec("cohort_from", "month", "first acquisition cohort month (inclusive)"),
        ParamSpec("cohort_to", "month", "last acquisition cohort month (inclusive)"),
        ParamSpec(
            "snapshot_date", "month", "monthly rule snapshot; default: the data-end snapshot"
        ),
        ParamSpec("snapshot_from", "month", "first monthly snapshot (inclusive)"),
        ParamSpec("snapshot_to", "month", "last monthly snapshot (inclusive)"),
        ParamSpec("months_since_first_order", "int", "retention month N", 1, 1, 60),
        ParamSpec("max_months", "int", "last month N of the retention curve", 12, 1, 60),
        ParamSpec("top_category", "slug", "top-level category name, e.g. electronics"),
        ParamSpec("seller_id", "int", "one seller", None, 1, 2**62),
        ParamSpec("limit", "int", "number of ranked rows", 10, 1, 100),
        ParamSpec("sort", "enum", "ranking direction", "highest", choices=("highest", "lowest")),
        # floor = the approved min_seller_lines_for_rate (checked against the KPI catalog at load)
        ParamSpec(
            "min_population", "int", "minimum seller population to rank a rate", 20, 20, 10**7
        ),
        ParamSpec(
            "dimension",
            "enum",
            "one session dimension",
            choices=("channel", "device_type", "landing_page_type", "visitor_type"),
        ),
        ParamSpec("dimension_value", "slug", "one value of the session dimension"),
    )
}
RANGES: tuple[tuple[str, str], ...] = (
    ("period_start", "period_end"),
    ("month_from", "month_to"),
    ("cohort_from", "cohort_to"),
    ("snapshot_from", "snapshot_to"),
)
_NULL_TYPES: dict[ParamKind, str] = {
    "date": "DATE",
    "month": "DATE",
    "int": "BIGINT",
    "enum": "TEXT",
    "slug": "TEXT",
}


class QueryTemplate(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    id: str = Field(pattern=r"^[a-z0-9_]+\.[a-z0-9_]+$")
    kpi: str
    breakdown: str = Field(pattern=r"^[a-z_]+$")
    title: str = Field(min_length=1)
    sources: tuple[str, ...] = Field(min_length=1)
    params: tuple[str, ...]
    required: tuple[str, ...] = ()
    key_columns: tuple[str, ...]
    sql: str = Field(min_length=1)

    @model_validator(mode="after")
    def _check(self) -> QueryTemplate:
        if not self.id.startswith(f"{self.kpi}."):
            raise ValueError(f"{self.id}: id must start with '{self.kpi}.'")
        unknown = set(self.params) - set(PARAMS)
        if unknown:
            raise ValueError(f"{self.id}: unknown parameters {sorted(unknown)}")
        if not set(self.required) <= set(self.params):
            raise ValueError(f"{self.id}: required parameters must be declared in params")
        tree = parse_template_sql(self.sql, self.id)
        used = {p.name for p in tree.find_all(exp.Placeholder)}
        if used != set(self.params):
            raise ValueError(
                f"{self.id}: placeholders {sorted(used)} differ from params {sorted(self.params)}"
            )
        ctes = {c.alias_or_name for c in tree.find_all(exp.CTE)}
        tables = {t.name for t in tree.find_all(exp.Table)} - ctes
        if any(t.args.get("db") or t.args.get("catalog") for t in tree.find_all(exp.Table)):
            raise ValueError(f"{self.id}: tables must not be schema-qualified (always mart)")
        if tables != set(self.sources):
            raise ValueError(
                f"{self.id}: tables {sorted(tables)} != sources {sorted(self.sources)}"
            )
        return self


class _TemplateFile(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    kpi: str
    templates: tuple[dict[str, object], ...] = Field(min_length=1)


def parse_template_sql(sql: str, template_id: str) -> exp.Expression:
    try:
        statements = [s for s in sqlglot.parse(sql, dialect=DIALECT) if s is not None]
    except sqlglot.errors.SqlglotError as exc:
        raise ValueError(f"{template_id}: SQL does not parse: {exc}") from exc
    if len(statements) != 1 or not isinstance(statements[0], exp.Select):
        raise ValueError(f"{template_id}: SQL must be exactly one SELECT")
    return statements[0]


def load_templates(directory: Path = DEFAULT_TEMPLATES_DIR) -> dict[str, QueryTemplate]:
    """Load every template file; ids and (kpi, breakdown) pairs must be unique (fails closed)."""
    if not directory.is_dir():
        raise ConfigError(f"query template directory not found: {directory}")
    out: dict[str, QueryTemplate] = {}
    pairs: set[tuple[str, str]] = set()
    for path in sorted(directory.glob("*.yaml")):
        try:
            raw = yaml.safe_load(path.read_text(encoding="utf-8"))
            f = _TemplateFile.model_validate(raw)
            if path.stem != f.kpi:
                raise ValueError(f"file {path.name} must be named after its kpi '{f.kpi}'")
            for item in f.templates:
                t = QueryTemplate.model_validate({**item, "kpi": f.kpi})
                if t.id in out:
                    raise ValueError(f"duplicate template id {t.id}")
                if (t.kpi, t.breakdown) in pairs:
                    raise ValueError(f"duplicate breakdown {t.breakdown} for {t.kpi}")
                pairs.add((t.kpi, t.breakdown))
                out[t.id] = t
        except (yaml.YAMLError, ValidationError, ValueError) as exc:
            raise ConfigError(f"invalid query template file {path.name}: {exc}") from exc
    if not out:
        raise ConfigError(f"no query templates in {directory}")
    return out


# ------------------------------------------------------------------------------ parameters
def _param_error(message: str) -> AgentError:
    return AgentError(ErrorCode.E_TEMPLATE_PARAM, message)


def _coerce(spec: ParamSpec, value: object) -> object:  # noqa: PLR0912 (one branch per kind)
    if value is None:
        return None
    if spec.kind in ("date", "month"):
        if isinstance(value, datetime):
            raise _param_error(f"{spec.name} must be a date, not a timestamp")
        if isinstance(value, str):
            try:
                value = date.fromisoformat(value)
            except ValueError as exc:
                raise _param_error(f"{spec.name} must be an ISO date (YYYY-MM-DD)") from exc
        if not isinstance(value, date):
            raise _param_error(f"{spec.name} must be a date")
        if spec.kind == "month" and value.day != 1:
            raise _param_error(f"{spec.name} must be the first day of a month")
        if not date(2000, 1, 1) <= value <= date(2100, 12, 31):
            raise _param_error(f"{spec.name} is out of range")
        return value
    if spec.kind == "int":
        if isinstance(value, bool) or not isinstance(value, int):
            raise _param_error(f"{spec.name} must be an integer")
        if spec.minimum is not None and value < spec.minimum:
            raise _param_error(f"{spec.name} must be at least {spec.minimum}")
        if spec.maximum is not None and value > spec.maximum:
            raise _param_error(f"{spec.name} must be at most {spec.maximum}")
        return value
    if not isinstance(value, str):
        raise _param_error(f"{spec.name} must be text")
    if spec.kind == "enum":
        if value not in spec.choices:
            raise _param_error(f"{spec.name} must be one of {', '.join(spec.choices)}")
        return value
    if not SLUG.fullmatch(value):
        raise _param_error(f"{spec.name} must be a lower-case identifier such as 'electronics'")
    return value


def bind_params(template: QueryTemplate, raw: Mapping[str, object] | None) -> dict[str, object]:
    """Validate the caller's parameters for this template; apply defaults (raises AgentError)."""
    raw = dict(raw or {})
    unknown = sorted(set(raw) - set(PARAMS))
    if unknown:
        raise _param_error(f"unknown parameters: {', '.join(unknown)}")
    not_here = sorted(set(raw) - set(template.params))
    if not_here:
        raise AgentError(
            ErrorCode.E_UNSUPPORTED,
            f"{template.id} does not accept {', '.join(not_here)}",
        )
    values: dict[str, object] = {}
    for name in template.params:
        spec = PARAMS[name]
        value = _coerce(spec, raw.get(name))
        if value is None:
            if name in template.required:
                raise _param_error(f"{name} is required for {template.id}")
            value = spec.default
        values[name] = value
    for lo, hi in RANGES:
        a, b = values.get(lo), values.get(hi)
        if isinstance(a, date) and isinstance(b, date) and a > b:
            raise _param_error(f"{lo} must not be after {hi}")
    return values


def _literal(spec: ParamSpec, value: object) -> exp.Expression:
    if value is None:
        return exp.cast(exp.Null(), _NULL_TYPES[spec.kind])
    if isinstance(value, date):
        return exp.cast(exp.Literal.string(value.isoformat()), "DATE")
    if isinstance(value, int):
        return exp.Literal.number(value)
    return exp.Literal.string(str(value))


def render(template: QueryTemplate, values: Mapping[str, object]) -> str:
    """Bind validated values into the template's SQL tree as typed literals and return the SQL."""
    if set(values) != set(template.params):
        raise _param_error(f"{template.id}: parameters must be bound with bind_params first")
    tree = parse_template_sql(template.sql, template.id)

    def substitute(node: exp.Expression) -> exp.Expression:
        if isinstance(node, exp.Placeholder):
            return _literal(PARAMS[node.name], values[node.name])
        return node

    out = tree.transform(substitute)
    if any(True for _ in out.find_all(exp.Placeholder)):
        raise _param_error(f"{template.id}: unbound placeholder")
    return out.sql(dialect=DIALECT)
