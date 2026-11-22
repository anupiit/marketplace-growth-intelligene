"""Typed model of ``config/seller_risk_ml.yaml``."""

from __future__ import annotations

import hashlib
import json
from datetime import date
from itertools import pairwise
from pathlib import Path
from typing import Literal, Self

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

from mgip.config.settings import PROJECT_ROOT
from mgip.exceptions import ConfigError

DEFAULT_PATH = PROJECT_ROOT / "config" / "seller_risk_ml.yaml"
RULE_STATES = ("low", "medium", "high", "insufficient_data")
MONTHS_PER_SNAPSHOT = 1


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class Target(_Strict):
    horizon_snapshots: int = Field(ge=1, le=12)
    population_states: tuple[str, ...]
    negatives_require_all_classified: bool

    @model_validator(mode="after")
    def _states(self) -> Self:
        bad = set(self.population_states) - set(RULE_STATES)
        if bad or not self.population_states:
            raise ValueError(f"unknown population states {sorted(bad)}")
        if "high" in self.population_states:
            raise ValueError(
                "the population predicts NEW high risk: 'high' at T is a separate task"
            )
        return self


class Features(_Strict):
    window_days: int = Field(gt=0)
    trend_recent_days: int = Field(gt=0)

    @model_validator(mode="after")
    def _trend(self) -> Self:
        if 2 * self.trend_recent_days > self.window_days:
            raise ValueError("trend sub-windows must fit twice into the feature window")
        return self


class Period(_Strict):
    first: date
    last: date

    @model_validator(mode="after")
    def _ordered(self) -> Self:
        if self.last < self.first:
            raise ValueError("period last < first")
        return self


class Split(_Strict):
    train: Period
    validation: Period
    test: Period


class LogisticCfg(_Strict):
    C: tuple[float, ...]
    class_weight: Literal["balanced"] | None
    max_iter: int = Field(gt=0)


class ForestCfg(_Strict):
    n_estimators: int = Field(gt=0)
    max_depth: tuple[int | None, ...]
    min_samples_leaf: tuple[int, ...]
    max_features: Literal["sqrt", "log2"] | float
    class_weight: Literal["balanced", "balanced_subsample"] | None


class Bootstrap(_Strict):
    resamples: int = Field(ge=100)
    seed: int


class Models(_Strict):
    random_seed: int
    selection_metric: Literal["average_precision"]
    logistic_regression: LogisticCfg
    random_forest: ForestCfg
    calibration: Literal["sigmoid", "isotonic", "none"]
    report_thresholds: tuple[float, ...]
    report_top_k_share: tuple[float, ...]
    bootstrap: Bootstrap


class SellerRiskMlConfig(_Strict):
    version: int
    feature_schema_version: str
    target: Target
    features: Features
    split: Split
    models: Models

    @model_validator(mode="after")
    def _purged_split(self) -> Self:
        """Each split's label horizon must end at or before the next split starts."""
        h = self.target.horizon_snapshots * MONTHS_PER_SNAPSHOT
        order = [self.split.train, self.split.validation, self.split.test]
        for earlier, later in pairwise(order):
            if add_months(earlier.last, h) > later.first:
                raise ValueError(
                    f"label horizon of the split ending {earlier.last} overlaps the split starting "
                    f"{later.first} (needs >= {h} months gap)"
                )
        return self

    def fingerprint(self) -> str:
        canonical = json.dumps(self.model_dump(mode="json"), sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def add_months(d: date, months: int) -> date:
    y, m = divmod(d.month - 1 + months, 12)
    return date(d.year + y, m + 1, d.day)


def load_ml_config(path: Path = DEFAULT_PATH) -> SellerRiskMlConfig:
    try:
        raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError) as exc:
        raise ConfigError(f"Cannot read seller-risk ML config {path}: {exc}") from exc
    try:
        return SellerRiskMlConfig.model_validate(raw)
    except ValidationError as exc:
        raise ConfigError(f"Invalid seller-risk ML config {path}: {exc}") from exc
