"""Typed model of ``config/customer_analytics.yaml`` plus the scoring and segmentation rules.

The scoring functions here are the single Python definition of recency, frequency and monetary
scores and of ordered segmentation. The SQL mart reads the same values from mart.customer_params
and mart.customer_segment_rules, and the reference implementation (reference.py) calls these
functions, so both sides share one rule set but not one implementation.
"""

from __future__ import annotations

from itertools import product
from pathlib import Path
from typing import Literal, Self

import numpy as np
import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

from mgip.config.settings import PROJECT_ROOT
from mgip.exceptions import ConfigError

DEFAULT_PATH = PROJECT_ROOT / "config" / "customer_analytics.yaml"
SCORES = (1, 2, 3, 4, 5)
SEGMENTS = ("new", "lost", "at_risk", "champions", "loyal", "potential_loyalist", "needs_attention")


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class Rfm(_Strict):
    recency_band_max_days: tuple[int, int, int, int]
    frequency_score_min_occasions: tuple[int, int, int, int]
    monetary_quantiles: Literal[5]

    @model_validator(mode="after")
    def _monotonic(self) -> Self:
        for name in ("recency_band_max_days", "frequency_score_min_occasions"):
            v = getattr(self, name)
            if list(v) != sorted(set(v)) or v[0] < 0:
                raise ValueError(f"rfm.{name} must be strictly increasing and non-negative")
        if self.frequency_score_min_occasions[0] < 2:  # noqa: PLR2004  (1 occasion is always score 1)
            raise ValueError("frequency_score_min_occasions must start at >= 2")
        return self


class SegmentRule(_Strict):
    segment: str
    recency_days_min: int | None = None
    recency_days_max: int | None = None
    tenure_days_min: int | None = None
    tenure_days_max: int | None = None
    r_min: int | None = Field(default=None, ge=1, le=5)
    r_max: int | None = Field(default=None, ge=1, le=5)
    f_min: int | None = Field(default=None, ge=1, le=5)
    f_max: int | None = Field(default=None, ge=1, le=5)
    m_min: int | None = Field(default=None, ge=1, le=5)
    m_max: int | None = Field(default=None, ge=1, le=5)

    def matches(self, recency: int, tenure: int, r: int, f: int, m: int) -> bool:
        checks = (
            (recency, self.recency_days_min, self.recency_days_max),
            (tenure, self.tenure_days_min, self.tenure_days_max),
            (r, self.r_min, self.r_max),
            (f, self.f_min, self.f_max),
            (m, self.m_min, self.m_max),
        )
        return all((lo is None or v >= lo) and (hi is None or v <= hi) for v, lo, hi in checks)

    @property
    def is_catch_all(self) -> bool:
        return all(getattr(self, k) is None for k in type(self).model_fields if k != "segment")


class CustomerAnalyticsConfig(_Strict):
    version: int
    inactivity_horizon_days: int = Field(gt=0)
    new_customer_window_days: int = Field(gt=0)
    asof_grid: Literal["monthly"]
    occasion_grouping: Literal["attributed_session"]
    rfm: Rfm
    segments: tuple[SegmentRule, ...] = Field(min_length=1)
    category_level: Literal["top"]

    @model_validator(mode="after")
    def _segments(self) -> Self:
        unknown = {s.segment for s in self.segments} - set(SEGMENTS)
        if unknown:
            raise ValueError(f"unknown segments: {sorted(unknown)}")
        if not self.segments[-1].is_catch_all:
            raise ValueError("the last segment rule must be a catch-all (no conditions)")
        if self.new_customer_window_days > self.inactivity_horizon_days:
            raise ValueError("new_customer_window_days must not exceed inactivity_horizon_days")
        return self

    # ------------------------------------------------------------------ scoring rules
    def recency_score(self, recency_days: int) -> int:
        return 5 - sum(1 for edge in self.rfm.recency_band_max_days if recency_days > edge)

    def frequency_score(self, occasions: int) -> int:
        return 1 + sum(1 for edge in self.rfm.frequency_score_min_occasions if occasions >= edge)

    def segment(self, recency: int, tenure: int, r: int, f: int, m: int) -> str:
        for rule in self.segments:
            if rule.matches(recency, tenure, r, f, m):
                return rule.segment
        raise ConfigError(
            "no segment rule matched (catch-all missing)"
        )  # unreachable after validation

    def churn_state(self, recency_days: int, tenure_days: int) -> str:
        h = self.inactivity_horizon_days
        if tenure_days < h:
            return "immature"
        return "active" if recency_days <= h else "observed_churned"

    def coverage_report(self, max_days: int = 1200) -> dict[str, int]:
        """Brute-force every (recency, tenure, f, m) combination: count which segment each lands in.

        Proves every eligible buyer gets exactly one segment (first match) and shows which
        segments are reachable. tenure >= recency always holds, and r is derived from recency.
        """
        counts = dict.fromkeys(SEGMENTS, 0)
        edges = {0, 1, 89, 90, 91, 179, 180, 181, 365, 366, max_days}
        for recency in range(0, max_days + 1):
            tenures = sorted({recency, *[t for t in edges if t >= recency]})
            r = self.recency_score(recency)
            for tenure, f, m in product(tenures, SCORES, SCORES):
                counts[self.segment(recency, tenure, r, f, m)] += 1
        return counts


def monetary_scores(values: np.ndarray, quantiles: int) -> np.ndarray:
    """Deterministic tie-aware quantile scores. value <= 0 -> 1. Equal values -> equal score."""
    values = np.asarray(values, dtype=object)
    out = np.ones(len(values), dtype=np.int64)
    positive = np.array([v > 0 for v in values], dtype=bool)
    pos_vals = values[positive]
    n = len(pos_vals)
    if n:
        sorted_vals = sorted(pos_vals)
        first_rank: dict[object, int] = {}
        for i, v in enumerate(sorted_vals, start=1):
            first_rank.setdefault(v, i)
        ranks = np.array([first_rank[v] for v in pos_vals], dtype=np.int64)
        out[positive] = 1 + (quantiles * (ranks - 1)) // n
    return out


def load_customer_config(path: Path = DEFAULT_PATH) -> CustomerAnalyticsConfig:
    try:
        raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError) as exc:
        raise ConfigError(f"Cannot read customer analytics config {path}: {exc}") from exc
    try:
        return CustomerAnalyticsConfig.model_validate(raw)
    except ValidationError as exc:
        raise ConfigError(f"Invalid customer analytics config {path}:\n{exc}") from exc
