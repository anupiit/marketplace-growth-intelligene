"""Website sessions, built to satisfy ``kpi_definitions.yaml#conversion_attribution``.

Session kinds:
  checkout       holds >= 1 attributed order inside the attribution window (converted)
  outside_window same customer, but it ended well before the order (window + 15 min or more)
  mismatch       contains the order's checkout but is registered to a different customer
  browse         regular non-converting traffic (registered or anonymous)
  bot            is_bot_traffic = true and never linked to an order

Counts are derived so that converted / eligible matches the profile's conversion target,
bots are ``bot_session_share`` of all sessions, and the anonymous share, bounce rate and
cart abandonment land near their configured targets.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from mgip.exceptions import ConfigError
from mgip.generation.context import GenerationContext
from mgip.generation.customers import CustomerState
from mgip.generation.orders import (
    ATTRIBUTED,
    CUSTOMER_MISMATCH,
    NO_SESSION,
    OUTSIDE_WINDOW,
    OrderState,
)
from mgip.generation.timeline import MINUTE, categorical, weighted_prefix_sample

KIND_CHECKOUT, KIND_OUTSIDE, KIND_MISMATCH, KIND_BROWSE, KIND_BOT = range(5)
CHUNK_SIZE = 500_000

# Minor behavioural assumptions (see docs/DATA_GENERATION.md)
OWN_CHANNEL_SHARE = 0.5  # registered sessions arriving via the customer's acquisition channel
BOT_BOUNCE_SHARE = 0.5
BOT_DESKTOP_SHARE = 0.8
BOT_DIRECT_SHARE = 0.6


@dataclass(frozen=True)
class SessionResult:
    frame: pd.DataFrame
    order_session_id: pd.Series  # Int64 per order (sorted order positions), NA = no session
    scenario: np.ndarray  # realized attribution scenario per order (after fallbacks)
    kind: np.ndarray  # per session (sorted), for diagnostics


@dataclass
class _Parts:
    start: list[np.ndarray]
    end: list[np.ndarray]
    customer: list[np.ndarray]
    channel: list[np.ndarray]
    device: list[np.ndarray]
    landing: list[np.ndarray]
    pages: list[np.ndarray]
    cart: list[np.ndarray]
    bounce: list[np.ndarray]
    bot: list[np.ndarray]
    kind: list[np.ndarray]

    def add(
        self,
        kind: int,
        start: np.ndarray,
        end: np.ndarray,
        customer: np.ndarray,
        channel: np.ndarray,
        device: np.ndarray,
        landing: np.ndarray,
        pages: np.ndarray,
        cart: np.ndarray,
        bounce: np.ndarray,
        bot: np.ndarray,
    ) -> None:
        self.start.append(start)
        self.end.append(end)
        self.customer.append(customer.astype(np.int64))
        self.channel.append(channel.astype(np.int8))
        self.device.append(device.astype(np.int8))
        self.landing.append(landing.astype(np.int8))
        self.pages.append(np.minimum(pages, 32_000).astype(np.int16))
        self.cart.append(cart.astype(bool))
        self.bounce.append(bounce.astype(bool))
        self.bot.append(bot.astype(bool))
        self.kind.append(np.full(start.size, kind, np.int8))


def build_sessions(
    ctx: GenerationContext, customers: CustomerState, orders: OrderState
) -> SessionResult:
    rng = ctx.rng("sessions")
    s_cfg = ctx.a.sessions
    attr_cfg = ctx.a.attribution
    window = ctx.attribution.attribution_window_minutes * MINUTE
    delay_max = attr_cfg.checkout_delay_minutes_max * MINUTE
    if delay_max > window:
        raise ConfigError("checkout_delay_minutes_max exceeds the KPI attribution window")
    tl = ctx.timeline
    channels = list(s_cfg.channel_mix)
    acq_to_channel = np.asarray(
        [channels.index(c) if c in channels else 0 for c in ctx.a.customers.acquisition_channels],
        dtype=np.int8,
    )
    scenario = orders.scenario.copy()
    t = orders.time
    cust = orders.customer_idx
    parts = _Parts([], [], [], [], [], [], [], [], [], [], [])

    def registered_channel(c: np.ndarray) -> np.ndarray:
        own = acq_to_channel[customers.acquisition_code[c]]
        mixed = categorical(rng, s_cfg.channel_mix, c.size)
        return np.where(rng.random(c.size) < OWN_CHANNEL_SHARE, own, mixed)

    # ---------------------------------------------------------------- A. checkout sessions
    attributed = np.flatnonzero(scenario == ATTRIBUTED)
    groups, inverse = np.unique(orders.session_group[attributed], return_inverse=True)
    last_time = np.full(groups.size, -np.inf)
    np.maximum.at(last_time, inverse, t[attributed])
    anchor_t = t[groups]
    start = np.maximum(anchor_t - rng.uniform(3.0, 40.0, groups.size) * MINUTE, 0.0)
    timed_out = rng.random(groups.size) < attr_cfg.session_timeout_before_checkout_share
    back = np.minimum(rng.uniform(0.0, 1.0, groups.size) * delay_max, last_time - start)
    end = np.where(
        timed_out,
        last_time - back,
        np.minimum(last_time + rng.uniform(0.5, 10.0, groups.size) * MINUTE, tl.snapshot),
    )
    g_cust = cust[groups]
    anonymous = rng.random(groups.size) < attr_cfg.anonymous_checkout_share
    n_c = groups.size
    parts.add(
        KIND_CHECKOUT,
        start,
        end,
        np.where(anonymous, -1, g_cust),
        np.where(anonymous, categorical(rng, s_cfg.channel_mix, n_c), registered_channel(g_cust)),
        categorical(rng, s_cfg.device_mix, n_c),
        categorical(rng, s_cfg.landing_pages, n_c),
        3 + rng.poisson(6, n_c),
        np.ones(n_c, bool),
        np.zeros(n_c, bool),
        np.zeros(n_c, bool),
    )

    # ---------------------------------------------------------------- B. outside-window sessions
    out = np.flatnonzero(scenario == OUTSIDE_WINDOW)
    gap = window + rng.uniform(15.0, 330.0, out.size) * MINUTE
    o_end = t[out] - gap
    o_start = o_end - rng.lognormal(np.log(s_cfg.median_duration_minutes), 0.6, out.size) * MINUTE
    ok = o_start >= np.maximum(customers.signup[cust[out]], 0.0)
    scenario[out[~ok]] = NO_SESSION
    out, o_start, o_end = out[ok], o_start[ok], o_end[ok]
    n_o = out.size
    parts.add(
        KIND_OUTSIDE,
        o_start,
        o_end,
        cust[out],
        registered_channel(cust[out]),
        categorical(rng, s_cfg.device_mix, n_o),
        categorical(rng, s_cfg.landing_pages, n_o),
        3 + rng.poisson(4, n_o),
        np.ones(n_o, bool),
        np.zeros(n_o, bool),
        np.zeros(n_o, bool),
    )

    # ---------------------------------------------------------------- C. customer-mismatch sessions
    mis = np.flatnonzero(scenario == CUSTOMER_MISMATCH)
    m_start = np.maximum(t[mis] - rng.uniform(3.0, 40.0, mis.size) * MINUTE, 0.0)
    m_end = np.minimum(t[mis] + rng.uniform(0.5, 10.0, mis.size) * MINUTE, tl.snapshot)
    other = _sample_customers(rng, customers, m_start)
    clash = other == cust[mis]
    other[clash] = _sample_customers(rng, customers, m_start[clash])
    ok = (other >= 0) & (other != cust[mis])
    scenario[mis[~ok]] = NO_SESSION
    mis, m_start, m_end, other = mis[ok], m_start[ok], m_end[ok], other[ok]
    n_m = mis.size
    parts.add(
        KIND_MISMATCH,
        m_start,
        m_end,
        other,
        registered_channel(other),
        categorical(rng, s_cfg.device_mix, n_m),
        categorical(rng, s_cfg.landing_pages, n_m),
        3 + rng.poisson(4, n_m),
        np.ones(n_m, bool),
        np.zeros(n_m, bool),
        np.zeros(n_m, bool),
    )

    # ---------------------------------------------------------------- D. derived volume targets
    eligible = round(n_c / ctx.profile.target_session_conversion_rate)
    n_browse = eligible - n_c - n_o - n_m
    if n_browse < 0:
        raise ConfigError(
            "target_session_conversion_rate is too high for the generated order volume"
        )
    n_bot = round(eligible * s_cfg.bot_session_share / (1.0 - s_cfg.bot_session_share))
    total = eligible + n_bot
    bot_bounce = BOT_BOUNCE_SHARE
    anon_needed = s_cfg.anonymous_session_share * total - anonymous.sum() - n_bot
    p_anon = float(np.clip(anon_needed / max(n_browse, 1), 0.0, 1.0))
    p_bounce = float(
        np.clip((s_cfg.bounce_rate_base * total - bot_bounce * n_bot) / max(n_browse, 1), 0.0, 0.95)
    )
    cart_sessions = n_c / (1.0 - s_cfg.target_cart_abandonment_rate)
    browse_cart = cart_sessions - n_c - n_o - n_m
    p_cart = float(np.clip(browse_cart / max(n_browse * (1.0 - p_bounce), 1.0), 0.0, 1.0))

    # ---------------------------------------------------------------- E. browse sessions (chunked)
    b_rng = ctx.rng("browse_sessions")
    for offset in range(0, n_browse, CHUNK_SIZE):
        k = min(CHUNK_SIZE, n_browse - offset)
        b_start = tl.sample(b_rng, 0.0, tl.snapshot - MINUTE, k)
        bounce = b_rng.random(k) < p_bounce
        dur = (
            np.where(
                bounce,
                b_rng.uniform(0.05, 1.0, k),
                b_rng.lognormal(np.log(s_cfg.median_duration_minutes), 0.9, k),
            )
            * MINUTE
        )
        b_end = np.minimum(b_start + dur, tl.snapshot)
        b_end[b_rng.random(k) < s_cfg.missing_end_share] = np.nan
        is_anon = b_rng.random(k) < p_anon
        b_cust = np.full(k, -1, np.int64)
        reg = np.flatnonzero(~is_anon)
        b_cust[reg] = _sample_customers(b_rng, customers, b_start[reg])
        channel = categorical(b_rng, s_cfg.channel_mix, k)
        has_c = b_cust >= 0
        own = acq_to_channel[customers.acquisition_code[b_cust[has_c]]]
        use_own = b_rng.random(int(has_c.sum())) < OWN_CHANNEL_SHARE
        channel[has_c] = np.where(use_own, own, channel[has_c])
        pages = np.where(bounce, 1, 2 + b_rng.poisson(4, k))
        cart = ~bounce & (b_rng.random(k) < p_cart)
        parts.add(
            KIND_BROWSE,
            b_start,
            b_end,
            b_cust,
            channel,
            categorical(b_rng, s_cfg.device_mix, k),
            categorical(b_rng, s_cfg.landing_pages, k),
            pages,
            cart,
            bounce,
            np.zeros(k, bool),
        )

    # ---------------------------------------------------------------- F. bot sessions
    bt_start = tl.sample(b_rng, 0.0, tl.snapshot - MINUTE, n_bot)
    bt_bounce = b_rng.random(n_bot) < bot_bounce
    bt_end = np.minimum(bt_start + b_rng.lognormal(np.log(2.0), 0.7, n_bot) * MINUTE, tl.snapshot)
    devices = list(s_cfg.device_mix)
    desktop = devices.index("desktop") if "desktop" in devices else 0
    is_desktop = b_rng.random(n_bot) < BOT_DESKTOP_SHARE
    bt_device = np.where(is_desktop, desktop, categorical(b_rng, s_cfg.device_mix, n_bot))
    direct = channels.index("direct") if "direct" in channels else 0
    bt_channel = np.where(
        b_rng.random(n_bot) < BOT_DIRECT_SHARE, direct, categorical(b_rng, s_cfg.channel_mix, n_bot)
    )
    parts.add(
        KIND_BOT,
        bt_start,
        bt_end,
        np.full(n_bot, -1),
        bt_channel,
        bt_device,
        categorical(b_rng, s_cfg.landing_pages, n_bot),
        np.where(bt_bounce, 1, 5 + b_rng.poisson(40, n_bot)),
        np.zeros(n_bot, bool),
        bt_bounce,
        np.ones(n_bot, bool),
    )

    return _assemble(ctx, parts, orders, scenario, groups, inverse, attributed, out, mis)


def _sample_customers(
    rng: np.random.Generator, customers: CustomerState, at: np.ndarray
) -> np.ndarray:
    """Registered customers (signed up by `at`), weighted by activity. -1 if none exist yet."""
    pos = weighted_prefix_sample(rng, customers.signup_sorted, customers.cum_weight, at)
    return np.where(pos >= 0, customers.by_signup[np.maximum(pos, 0)], -1)


def _assemble(
    ctx: GenerationContext,
    parts: _Parts,
    orders: OrderState,
    scenario: np.ndarray,
    groups: np.ndarray,
    inverse: np.ndarray,
    attributed: np.ndarray,
    out: np.ndarray,
    mis: np.ndarray,
) -> SessionResult:
    start = np.concatenate(parts.start)
    order = np.lexsort((np.arange(start.size), start))  # session_id follows start time
    rank = np.empty_like(order)
    rank[order] = np.arange(order.size)
    session_id = rank + 1  # id of each session in construction order

    n_c, n_o = groups.size, out.size
    order_sid = np.full(orders.n, -1, np.int64)
    order_sid[attributed] = session_id[inverse]
    order_sid[out] = session_id[n_c : n_c + n_o]
    order_sid[mis] = session_id[n_c + n_o : n_c + n_o + mis.size]

    s = ctx.a.sessions
    customer = np.concatenate(parts.customer)[order]

    def cat(values: list[np.ndarray], labels: list[str]) -> pd.Categorical[str]:
        codes = np.concatenate(values)[order].astype(np.int64)
        return pd.Categorical.from_codes(codes, categories=pd.Index(labels))

    frame = pd.DataFrame(
        {
            "session_id": np.arange(1, start.size + 1, dtype=np.int64),
            "customer_id": pd.array(np.where(customer >= 0, customer + 1, 0), dtype="Int64"),
            "session_start_ts": ctx.timeline.to_timestamps(start[order]),
            "session_end_ts": ctx.timeline.to_timestamps(np.concatenate(parts.end)[order]),
            "channel": cat(parts.channel, list(s.channel_mix)),
            "device_type": cat(parts.device, list(s.device_mix)),
            "landing_page_type": cat(parts.landing, list(s.landing_pages)),
            "pages_viewed": np.concatenate(parts.pages)[order],
            "added_to_cart": np.concatenate(parts.cart)[order],
            "is_bounce": np.concatenate(parts.bounce)[order],
            "is_bot_traffic": np.concatenate(parts.bot)[order],
        }
    )
    frame.loc[customer < 0, "customer_id"] = pd.NA
    sid = pd.array(np.where(order_sid >= 0, order_sid, 0), dtype="Int64")
    sid[order_sid < 0] = pd.NA
    return SessionResult(frame, pd.Series(sid), scenario, np.concatenate(parts.kind)[order])
