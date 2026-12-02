"""Versioned materiality thresholds for the insight rules (``config/insight_rules.yaml``)."""

from __future__ import annotations

from decimal import Decimal
from functools import lru_cache
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from mgip.config.settings import PROJECT_ROOT

DEFAULT_RULES_PATH = PROJECT_ROOT / "config" / "insight_rules.yaml"  # the current version (2)
# version 1, kept byte-identical for reproducibility of the Phase 9B calibration
V1_RULES_PATH = PROJECT_ROOT / "config" / "insight_rules_v1.yaml"
RULE_IDS = ("I01", "I02", "I03", "I04", "I05", "I06", "I07")


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class AmountThresholds(_Strict):
    min_relative_change: Decimal = Field(gt=0)
    min_abs_share_of_larger: Decimal = Field(ge=0)


class RateThresholds(_Strict):
    min_abs_change_pp: Decimal = Field(gt=0)
    min_relative_change: Decimal = Field(ge=0)
    min_population: int = Field(ge=1)


class SegmentThresholds(_Strict):
    min_abs_change_pp: Decimal = Field(gt=0)
    min_population: int = Field(ge=1)


class Materiality(_Strict):
    amount: AmountThresholds
    rate: RateThresholds
    segment_rate: SegmentThresholds


class I01Config(_Strict):
    """v1: percentage-point gap of the two relative changes (P1 found it scale-sensitive).
    v2: relative change of the NMV-to-GMV ratio (approved correction P1)."""

    criterion: Literal["relative_gap_pp", "nmv_gmv_ratio"] = "relative_gap_pp"
    min_relative_gap_pp: Decimal | None = Field(default=None, gt=0)
    min_ratio_change: Decimal | None = Field(default=None, gt=0)

    @model_validator(mode="after")
    def _one_threshold(self) -> I01Config:
        need = "min_relative_gap_pp" if self.criterion == "relative_gap_pp" else "min_ratio_change"
        if getattr(self, need) is None:
            raise ValueError(f"I01 criterion '{self.criterion}' needs {need}")
        return self


class I02Config(_Strict):
    history_months: int = Field(ge=3, le=24)


class I03Config(_Strict):
    top_n: int = Field(ge=1, le=50)
    min_share: Decimal = Field(gt=0, le=1)
    min_share_change_pp: Decimal = Field(gt=0)
    min_sellers_in_scope: int = Field(ge=2)


class SegmentRuleConfig(_Strict):
    """I04 / I05. ``min_period_days`` (approved correction P2, v2 = 89: the shortest span of three
    calendar months) keeps monthly comparisons out; the v1 default of 1 day applies no limit."""

    min_period_days: int = Field(default=1, ge=1, le=366)


class I06Config(_Strict):
    min_share_of_change: Decimal = Field(gt=0, le=1)


class RuleSettings(_Strict):
    I01: I01Config
    I02: I02Config
    I03: I03Config
    I04: SegmentRuleConfig = SegmentRuleConfig()
    I05: SegmentRuleConfig = SegmentRuleConfig()
    I06: I06Config


class DiagnosticsConfig(_Strict):
    """Phase 9C root-cause exploration (design §7)."""

    max_dimensions: int = Field(default=6, ge=1, le=10)
    max_template_calls: int = Field(default=12, ge=2, le=40)
    top_segments: int = Field(default=10, ge=1, le=100)  # shown per dimension; rest = residual
    contributors_shown: int = Field(default=3, ge=1, le=10)  # per direction in statements
    days_min_abs_change: Decimal = Field(default=Decimal("0.25"), gt=0)  # design §6.2 "days"


class InsightConfig(_Strict):
    version: int = Field(ge=1)
    materiality: Materiality
    rules: RuleSettings
    priority: tuple[str, ...]
    diagnostics: DiagnosticsConfig = DiagnosticsConfig()

    @field_validator("priority")
    @classmethod
    def _all_rules(cls, v: tuple[str, ...]) -> tuple[str, ...]:
        if sorted(v) != sorted(RULE_IDS):
            raise ValueError(f"priority must list each of {RULE_IDS} exactly once")
        return v


def load_insight_config(path: Path | None = None) -> InsightConfig:
    raw = yaml.safe_load((path or DEFAULT_RULES_PATH).read_text(encoding="utf-8"))
    return InsightConfig.model_validate(raw)


@lru_cache(maxsize=1)
def default_insight_config() -> InsightConfig:
    return load_insight_config()
