"""Typed loader and validator for ``config/kpi_definitions.yaml``.

The catalog is the single source of truth for KPI semantics and conversion attribution
rules. Validating it here means a malformed definition fails in CI, not in a dashboard.
"""

from __future__ import annotations

from pathlib import Path
from typing import Literal, Self

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

from mgip.config.settings import PROJECT_ROOT
from mgip.exceptions import ConfigError

DEFAULT_CATALOG_PATH = PROJECT_ROOT / "config" / "kpi_definitions.yaml"

Aggregation = Literal["sum", "count", "ratio", "mean"]
Unit = Literal["currency", "count", "ratio", "days"]

REQUIRED_ATTRIBUTION_RULES = frozenset(
    {
        "eligible_session",
        "attributed_order",
        "converted_session",
        "multiple_orders_per_session",
        "anonymous_sessions",
        "unattributed_orders",
        "period_assignment",
        "denominator",
    }
)


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class KpiDefinition(_Strict):
    id: str = Field(pattern=r"^[a-z][a-z0-9_]*$")
    name: str = Field(min_length=1)
    business_meaning: str = Field(min_length=1)
    formula: str = Field(min_length=1)
    aggregation: Aggregation
    numerator: str = Field(min_length=1)
    denominator: str | None
    unit: Unit
    direction: Literal["higher_is_better", "lower_is_better"]
    grain: str = Field(min_length=1)
    period_date: str = Field(min_length=1)
    sources: tuple[str, ...] = Field(min_length=1)
    null_handling: str = Field(min_length=1)
    edge_cases: tuple[str, ...] = Field(min_length=1)

    @model_validator(mode="after")
    def _check_consistency(self) -> Self:
        needs_denominator = self.aggregation in ("ratio", "mean")
        if needs_denominator and not self.denominator:
            raise ValueError(f"{self.id}: aggregation '{self.aggregation}' requires a denominator")
        if not needs_denominator and self.denominator is not None:
            raise ValueError(
                f"{self.id}: aggregation '{self.aggregation}' must not set a denominator"
            )
        if self.aggregation == "ratio" and self.unit != "ratio":
            raise ValueError(f"{self.id}: ratio aggregation must use unit 'ratio'")
        if self.aggregation == "count" and self.unit != "count":
            raise ValueError(f"{self.id}: count aggregation must use unit 'count'")
        bad_sources = [s for s in self.sources if not s.startswith("mart.")]
        if bad_sources:
            raise ValueError(f"{self.id}: KPI sources must be mart objects, got {bad_sources}")
        return self


class SharedDefinitions(_Strict):
    period_timezone: Literal["UTC"]
    order_statuses: tuple[str, ...]
    return_statuses: tuple[str, ...]
    completed_return_statuses: tuple[str, ...]
    seller_fault_cancellation_reasons: tuple[str, ...]
    seller_fault_return_reasons: tuple[str, ...]
    seller_handling_sla_days: int = Field(gt=0)
    return_window_days: int = Field(gt=0)
    negative_review_max_rating: int = Field(ge=1, le=4)
    min_seller_lines_for_rate: int = Field(gt=0)

    @model_validator(mode="after")
    def _check_statuses(self) -> Self:
        if "cancelled" not in self.order_statuses:
            raise ValueError("order_statuses must include 'cancelled'")
        if not set(self.completed_return_statuses) <= set(self.return_statuses):
            raise ValueError("completed_return_statuses must be a subset of return_statuses")
        return self


class AttributionRules(_Strict):
    model: Literal["checkout_session"]
    description: str
    attribution_window_minutes: int = Field(gt=0, le=24 * 60)
    exclude_bot_sessions: bool
    require_customer_match: bool
    rules: dict[str, str]

    @model_validator(mode="after")
    def _check_rules(self) -> Self:
        missing = REQUIRED_ATTRIBUTION_RULES - self.rules.keys()
        if missing:
            raise ValueError(f"conversion_attribution.rules missing: {sorted(missing)}")
        return self


class KpiCatalog(_Strict):
    version: int
    shared_definitions: SharedDefinitions
    conversion_attribution: AttributionRules
    kpis: tuple[KpiDefinition, ...] = Field(min_length=10)

    @model_validator(mode="after")
    def _unique_ids(self) -> Self:
        ids = [k.id for k in self.kpis]
        duplicates = sorted({i for i in ids if ids.count(i) > 1})
        if duplicates:
            raise ValueError(f"duplicate KPI ids: {duplicates}")
        return self

    def get(self, kpi_id: str) -> KpiDefinition:
        for kpi in self.kpis:
            if kpi.id == kpi_id:
                return kpi
        raise KeyError(kpi_id)

    @property
    def ids(self) -> tuple[str, ...]:
        return tuple(k.id for k in self.kpis)


def load_kpi_catalog(path: Path = DEFAULT_CATALOG_PATH) -> KpiCatalog:
    """Load and validate the KPI catalog, raising ConfigError with context on failure."""
    try:
        with path.open(encoding="utf-8") as fh:
            raw = yaml.safe_load(fh)
    except (OSError, yaml.YAMLError) as exc:
        raise ConfigError(f"Cannot read KPI catalog {path}: {exc}") from exc
    try:
        return KpiCatalog.model_validate(raw)
    except ValidationError as exc:
        raise ConfigError(f"Invalid KPI catalog {path}:\n{exc}") from exc
