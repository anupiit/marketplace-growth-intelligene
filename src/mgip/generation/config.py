"""Typed, validated model of ``config/data_generation.yaml``.

Business definitions (statuses, fault reasons, SLA days, attribution window) are not
duplicated here. The generator reads them from the KPI catalog, so the two configs
can't contradict each other.
"""

from __future__ import annotations

import hashlib
import json
from datetime import date
from pathlib import Path
from typing import Literal, Self

import numpy as np
import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator, model_validator

from mgip.config.settings import PROJECT_ROOT
from mgip.exceptions import ConfigError

DEFAULT_GENERATION_CONFIG_PATH = PROJECT_ROOT / "config" / "data_generation.yaml"

Distribution = dict[str, float]
SUM_TOLERANCE = 1e-6


def _check_distribution(dist: Distribution, name: str) -> Distribution:
    if not dist:
        raise ValueError(f"{name} must not be empty")
    if any(v < 0 for v in dist.values()):
        raise ValueError(f"{name} has negative weights")
    if abs(sum(dist.values()) - 1.0) > SUM_TOLERANCE:
        raise ValueError(f"{name} must sum to 1.0 (got {sum(dist.values()):.6f})")
    return dist


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class TimeWindow(_Strict):
    start_date: date
    end_date: date
    timezone: str

    @model_validator(mode="after")
    def _check(self) -> Self:
        if self.end_date <= self.start_date:
            raise ValueError("end_date must be after start_date")
        if self.timezone != "UTC":
            raise ValueError("only UTC is supported (KPI periods are UTC days)")
        return self


class Profile(_Strict):
    target_orders: int = Field(gt=0)
    customers: int = Field(gt=0)
    sellers: int = Field(gt=0)
    products: int = Field(gt=0)
    target_session_conversion_rate: float = Field(gt=0, lt=1)

    @model_validator(mode="after")
    def _check(self) -> Self:
        if self.products < self.sellers:
            raise ValueError("every seller needs at least one product (products >= sellers)")
        return self


class Demand(_Strict):
    yearly_growth_rate: float = Field(gt=-1)
    weekly_seasonality: tuple[float, ...] = Field(min_length=7, max_length=7)
    monthly_seasonality: tuple[float, ...] = Field(min_length=12, max_length=12)
    hour_of_day_weights: tuple[float, ...] = Field(min_length=24, max_length=24)

    @field_validator("weekly_seasonality", "monthly_seasonality", "hour_of_day_weights")
    @classmethod
    def _positive(cls, v: tuple[float, ...]) -> tuple[float, ...]:
        if any(x <= 0 for x in v):
            raise ValueError("seasonality weights must be positive")
        return v


class Customers(_Strict):
    acquisition_channels: Distribution
    repeat_behavior: str
    regions: Distribution
    country: str
    marketing_opt_in_rate: float = Field(ge=0, le=1)
    never_purchase_share: float = Field(ge=0, lt=1)
    first_order_delay_mean_days: float = Field(gt=0)
    mean_active_lifetime_days: float = Field(gt=0)
    purchase_rate_gamma_shape: float = Field(gt=0)

    @field_validator("acquisition_channels", "regions")
    @classmethod
    def _dist(cls, v: Distribution) -> Distribution:
        return _check_distribution(v, "customers distribution")


class Sessions(_Strict):
    device_mix: Distribution
    anonymous_session_share: float = Field(ge=0, le=1)
    bounce_rate_base: float = Field(ge=0, lt=1)
    bot_session_share: float = Field(ge=0, lt=0.5)
    channel_mix: Distribution
    landing_pages: Distribution
    median_duration_minutes: float = Field(gt=0)
    target_cart_abandonment_rate: float = Field(gt=0, lt=1)
    missing_end_share: float = Field(ge=0, lt=0.1)

    @field_validator("device_mix", "channel_mix", "landing_pages")
    @classmethod
    def _dist(cls, v: Distribution) -> Distribution:
        return _check_distribution(v, "sessions distribution")


class Attribution(_Strict):
    attributed_order_share: float = Field(gt=0, le=1)
    checkout_delay_minutes_max: float = Field(ge=0)
    multi_order_session_share: float = Field(ge=0, lt=1)
    anonymous_checkout_share: float = Field(ge=0, le=1)
    session_timeout_before_checkout_share: float = Field(ge=0, le=1)
    unattributed_scenarios: Distribution

    @field_validator("unattributed_scenarios")
    @classmethod
    def _dist(cls, v: Distribution) -> Distribution:
        allowed = {"no_session", "outside_window", "customer_mismatch"}
        if not set(v) <= allowed:
            raise ValueError(f"unattributed_scenarios keys must be within {sorted(allowed)}")
        return _check_distribution(v, "unattributed_scenarios")


class Orders(_Strict):
    items_per_order_poisson_lambda: float = Field(ge=0)
    quantity_extra_poisson_lambda: float = Field(ge=0)
    max_quantity: int = Field(ge=1)
    same_seller_item_share: float = Field(ge=0, le=1)
    promo_usage_rate: float = Field(ge=0, le=1)
    cancellation_rate_base: float = Field(ge=0, lt=1)
    cancellation_reasons: Distribution
    customer_cancel_slow_after_days: float = Field(gt=0)
    tax_rate: float = Field(ge=0, lt=1)
    annual_price_inflation: float = Field(ge=0, lt=1)

    @field_validator("cancellation_reasons")
    @classmethod
    def _dist(cls, v: Distribution) -> Distribution:
        return _check_distribution(v, "cancellation_reasons")


class Discounts(_Strict):
    seller_markdown_rate: float = Field(ge=0, le=1)
    markdown_depth_range: tuple[float, float]
    holiday_months: tuple[int, ...]
    holiday_promo_multiplier: float = Field(gt=0)
    first_order_promo_multiplier: float = Field(gt=0)
    promo_codes: dict[str, float]

    @model_validator(mode="after")
    def _check(self) -> Self:
        lo, hi = self.markdown_depth_range
        if not 0 <= lo <= hi < 1:
            raise ValueError("markdown_depth_range must satisfy 0 <= lo <= hi < 1")
        required = {"WELCOME10", "SAVE5", "SAVE10", "HOLIDAY15"}
        if set(self.promo_codes) != required:
            raise ValueError(f"promo_codes must be exactly {sorted(required)}")
        if any(not 0 < p < 1 for p in self.promo_codes.values()):
            raise ValueError("promo percentages must be in (0, 1)")
        return self


class Payments(_Strict):
    methods: Distribution
    failure_rate: float = Field(ge=0, lt=1)
    retry_success_share: float = Field(ge=0, le=1)
    credit_card_installments: Distribution
    bank_transfer_median_delay_hours: float = Field(gt=0)

    @field_validator("methods", "credit_card_installments")
    @classmethod
    def _dist(cls, v: Distribution) -> Distribution:
        return _check_distribution(v, "payments distribution")


class QualityBeta(_Strict):
    alpha: float = Field(gt=0)
    beta: float = Field(gt=0)

    @property
    def mean(self) -> float:
        return self.alpha / (self.alpha + self.beta)


class Sellers(_Strict):
    tiers: Distribution
    quality_beta: QualityBeta
    tier_quality_noise_sd: float = Field(ge=0)
    pre_window_share: float = Field(ge=0, le=1)
    size_lognormal_sigma: float = Field(ge=0)

    @field_validator("tiers")
    @classmethod
    def _dist(cls, v: Distribution) -> Distribution:
        if set(v) != {"bronze", "silver", "gold"}:
            raise ValueError("tiers must be bronze, silver, gold")
        return _check_distribution(v, "tiers")


class Products(_Strict):
    pre_window_share: float = Field(ge=0, le=1)
    primary_category_share: float = Field(ge=0, le=1)
    cost_ratio_range: tuple[float, float]
    charm_pricing_share: float = Field(ge=0, le=1)
    inactive_share: float = Field(ge=0, lt=1)
    popularity_lognormal_sigma: float = Field(ge=0)


class Carrier(_Strict):
    share: float = Field(gt=0, le=1)
    extra_delay_mean_days: float = Field(ge=0)


class ShippingMethod(_Strict):
    promised_days: int = Field(gt=0)
    share: float = Field(gt=0, le=1)
    fee: float = Field(ge=0)
    free_threshold: float | None
    base_transit_days: float = Field(gt=0)


class Handling(_Strict):
    best_median_hours: float = Field(gt=0)
    quality_penalty_hours: float = Field(ge=0)
    sigma: float = Field(gt=0)


class Shipments(_Strict):
    carriers: dict[str, Carrier]
    methods: dict[str, ShippingMethod]
    transit_gamma_shape: float = Field(gt=0)
    handling: Handling
    lost_rate: float = Field(ge=0, lt=0.1)
    lost_declared_after_days: float = Field(gt=0)

    @model_validator(mode="after")
    def _check(self) -> Self:
        _check_distribution({k: c.share for k, c in self.carriers.items()}, "carrier shares")
        _check_distribution({k: m.share for k, m in self.methods.items()}, "shipping method shares")
        return self


class Delay(_Strict):
    """A lifecycle delay in days. Only ``uniform`` is implemented (the historic form)."""

    distribution: Literal["uniform"] = "uniform"
    low_days: float = Field(ge=0)
    high_days: float = Field(gt=0)

    @model_validator(mode="after")
    def _ordered(self) -> Self:
        if self.high_days < self.low_days:
            raise ValueError("delay high_days must be >= low_days")
        return self

    def sample(self, rng: np.random.Generator, n: int) -> np.ndarray:
        drawn: np.ndarray = rng.uniform(self.low_days, self.high_days, n)
        return drawn


class ReturnLifecycle(_Strict):
    """Authorization-first process: request -> approve | reject -> (approved) receive -> refund."""

    request_to_decision: Delay  # approval or rejection
    approval_to_receipt: Delay
    receipt_to_refund: Delay


# The delays hard-coded before generator 0.2.0. Used when a config has no ``lifecycle`` block,
# so configs written before Phase 5B still generate (and hash) exactly as they did.
LEGACY_RETURN_LIFECYCLE = ReturnLifecycle(
    request_to_decision=Delay(low_days=0.5, high_days=3.0),
    approval_to_receipt=Delay(low_days=2.0, high_days=10.0),
    receipt_to_refund=Delay(low_days=0.5, high_days=3.0),
)


class Returns(_Strict):
    return_rate_base: float = Field(ge=0, lt=1)
    reasons: Distribution
    statuses: Distribution
    request_delay_mean_days: float = Field(gt=0)
    partial_refund_share: float = Field(ge=0, le=1)
    seller_quality_effect: float = Field(ge=0, le=1)
    seller_fault_quality_exponent: float = Field(ge=0)
    lifecycle: ReturnLifecycle | None = None  # Phase 5B; None = LEGACY_RETURN_LIFECYCLE

    @property
    def effective_lifecycle(self) -> ReturnLifecycle:
        return self.lifecycle or LEGACY_RETURN_LIFECYCLE

    @field_validator("reasons", "statuses")
    @classmethod
    def _dist(cls, v: Distribution) -> Distribution:
        return _check_distribution(v, "returns distribution")


class RatingAdjustments(_Strict):
    late_delivery: float
    seller_fault_return: float
    other_return: float
    seller_quality_slope: float


class Reviews(_Strict):
    verified_review_rate: float = Field(gt=0, lt=1)
    unverified_reviews_per_1k_lines: float = Field(ge=0)
    review_text_rate: float = Field(ge=0, le=1)
    rating_distribution: Distribution
    max_days_after_delivery: float = Field(gt=0)
    delay_mean_days: float = Field(gt=0)
    negative_experience_review_boost: float = Field(ge=1)
    rating_adjustments: RatingAdjustments

    @field_validator("rating_distribution")
    @classmethod
    def _dist(cls, v: Distribution) -> Distribution:
        if set(v) != {"1", "2", "3", "4", "5"}:
            raise ValueError("rating_distribution keys must be '1'..'5'")
        return _check_distribution(v, "rating_distribution")


class Assumptions(_Strict):
    demand: Demand
    customers: Customers
    sessions: Sessions
    attribution: Attribution
    orders: Orders
    discounts: Discounts
    payments: Payments
    sellers: Sellers
    products: Products
    shipments: Shipments
    returns: Returns
    reviews: Reviews


class CategoryConfig(_Strict):
    name: str
    commission_rate: float = Field(gt=0, lt=1)
    price_range: tuple[float, float]
    return_multiplier: float = Field(ge=0)
    subcategories: tuple[str, ...] = Field(min_length=1)

    @model_validator(mode="after")
    def _check(self) -> Self:
        lo, hi = self.price_range
        if not 0 < lo < hi:
            raise ValueError(f"{self.name}: price_range must satisfy 0 < lo < hi")
        return self


class GeneratorConfig(_Strict):
    version: int
    time_window: TimeWindow
    profiles: dict[str, Profile]
    currency: str
    assumptions: Assumptions
    categories: tuple[CategoryConfig, ...] = Field(min_length=1)

    @model_validator(mode="after")
    def _unique_category_names(self) -> Self:
        names = [c.name for c in self.categories]
        names += [s for c in self.categories for s in c.subcategories]
        if len(names) != len(set(names)):
            raise ValueError("category and subcategory names must be globally unique")
        return self

    def profile(self, name: str) -> Profile:
        try:
            return self.profiles[name]
        except KeyError as exc:
            raise ConfigError(
                f"Unknown profile '{name}'. Available: {sorted(self.profiles)}"
            ) from exc

    def fingerprint(self) -> str:
        """Stable SHA-256 of the validated configuration (independent of YAML formatting).

        Optional blocks added after schema 2.0.0 are left out while unset, so the config_hash
        stored in a pre-Phase-5B manifest still verifies.
        """
        dump = self.model_dump(mode="json")
        if dump["assumptions"]["returns"].get("lifecycle") is None:
            dump["assumptions"]["returns"].pop("lifecycle", None)
        canonical = json.dumps(dump, sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def load_generation_config(path: Path = DEFAULT_GENERATION_CONFIG_PATH) -> GeneratorConfig:
    try:
        with path.open(encoding="utf-8") as fh:
            raw = yaml.safe_load(fh)
    except (OSError, yaml.YAMLError) as exc:
        raise ConfigError(f"Cannot read generation config {path}: {exc}") from exc
    try:
        return GeneratorConfig.model_validate(raw)
    except ValidationError as exc:
        raise ConfigError(f"Invalid generation config {path}:\n{exc}") from exc
