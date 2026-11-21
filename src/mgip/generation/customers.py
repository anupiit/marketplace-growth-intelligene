"""Customers and their purchase histories (order timestamps per customer).

Purchase model (input assumptions, see config):
  * signup times follow the demand intensity curve (growth x seasonality);
  * a share of customers never purchase;
  * the first order comes signup + 1h + Exponential(first_order_delay_mean_days);
  * after that, each customer stays active for Exponential(mean_active_lifetime_days)
    (then churns) and buys at rate s * r_i with r_i ~ Gamma(k, 1/k). Per-customer counts
    are therefore negative-binomial;
  * the scale s is solved so the expected total matches the profile's target order count.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from mgip.exceptions import ConfigError
from mgip.generation.context import GenerationContext
from mgip.generation.timeline import HOUR, categorical


@dataclass(frozen=True)
class CustomerState:
    frame: pd.DataFrame
    signup: np.ndarray  # day offsets
    rate: np.ndarray  # latent relative purchase rate
    is_buyer: np.ndarray
    lifetime_days: np.ndarray
    acquisition_code: np.ndarray
    # Customers sorted by signup, with cumulative "activity" weights for time-constrained sampling
    by_signup: np.ndarray
    signup_sorted: np.ndarray
    cum_weight: np.ndarray


@dataclass(frozen=True)
class OrderSchedule:
    customer_idx: np.ndarray
    order_time: np.ndarray
    is_first: np.ndarray


def build_customers(ctx: GenerationContext) -> CustomerState:
    rng = ctx.rng("customers")
    cfg = ctx.a.customers
    n = ctx.profile.customers
    tl = ctx.timeline

    signup = tl.sample(rng, 0.0, tl.snapshot - 1.0, n)
    channel_code = categorical(rng, cfg.acquisition_channels, n)
    region_code = categorical(rng, cfg.regions, n)
    rate = rng.gamma(cfg.purchase_rate_gamma_shape, 1.0 / cfg.purchase_rate_gamma_shape, n)
    lifetime = rng.exponential(cfg.mean_active_lifetime_days, n)
    is_buyer = rng.random(n) >= cfg.never_purchase_share

    frame = pd.DataFrame(
        {
            "customer_id": np.arange(1, n + 1, dtype=np.int64),
            "signup_ts": tl.to_timestamps(signup),
            "country": cfg.country,
            "region": np.asarray(list(cfg.regions), dtype=object)[region_code],
            "city": rng.choice(ctx.pools.cities, n),
            "acquisition_channel": np.asarray(list(cfg.acquisition_channels), dtype=object)[
                channel_code
            ],
            "marketing_opt_in": rng.random(n) < cfg.marketing_opt_in_rate,
        }
    )
    by_signup = np.argsort(signup, kind="stable")
    # Session/review activity weight: active buyers browse more, but everyone browses a little
    weight = 0.3 + rate[by_signup] * is_buyer[by_signup]
    cum_weight = np.concatenate([[0.0], np.cumsum(weight)])
    return CustomerState(
        frame,
        signup,
        rate,
        is_buyer,
        lifetime,
        channel_code,
        by_signup,
        signup[by_signup],
        cum_weight,
    )


def build_order_schedule(
    ctx: GenerationContext, customers: CustomerState, target_orders: int
) -> OrderSchedule:
    """Return per-order (customer, time, is_first) arrays, not yet sorted or attributed."""
    rng = ctx.rng("orders")
    cfg = ctx.a.customers
    tl = ctx.timeline

    first = (
        customers.signup
        + HOUR
        + rng.exponential(cfg.first_order_delay_mean_days, customers.signup.size)
    )
    buyer = customers.is_buyer & (first < tl.snapshot - HOUR)
    buyers = np.flatnonzero(buyer)
    first_b = first[buyers]
    active_end = np.minimum(first_b + customers.lifetime_days[buyers], tl.snapshot - HOUR)
    exposure_years = np.maximum(active_end - first_b, 0.0) / 365.25
    base = customers.rate[buyers] * exposure_years

    repeats_needed = target_orders - buyers.size
    if repeats_needed <= 0 or base.sum() <= 0:
        raise ConfigError(
            f"Profile infeasible: {buyers.size} first orders already exceed "
            f"target_orders={target_orders}. Lower customers or raise target_orders."
        )
    scale = repeats_needed / base.sum()
    n_repeat = rng.poisson(scale * base)

    rep_customer = np.repeat(buyers, n_repeat)
    rep_lo = np.repeat(first_b, n_repeat) + 1.0 / 1440.0
    rep_hi = np.repeat(active_end, n_repeat)
    rep_time = tl.sample(rng, rep_lo, rep_hi)

    customer_idx = np.concatenate([buyers, rep_customer])
    order_time = np.concatenate([first_b, rep_time])
    is_first = np.concatenate([np.ones(buyers.size, bool), np.zeros(rep_customer.size, bool)])
    return OrderSchedule(customer_idx, order_time, is_first)
