"""Orders, attribution scenarios, order lines and pricing (integer cents)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from mgip.generation.catalog import ProductState
from mgip.generation.context import GenerationContext
from mgip.generation.customers import CustomerState, build_order_schedule
from mgip.generation.money import pct_of_cents, round_half_up
from mgip.generation.timeline import MINUTE, categorical

# Attribution scenario codes (the reasons come from mgip.analytics.attribution)
ATTRIBUTED, NO_SESSION, OUTSIDE_WINDOW, CUSTOMER_MISMATCH = 0, 1, 2, 3
SCENARIO_CODES = {
    "no_session": NO_SESSION,
    "outside_window": OUTSIDE_WINDOW,
    "customer_mismatch": CUSTOMER_MISMATCH,
}

# Promo code choice among promo orders (minor assumptions; see docs/DATA_GENERATION.md)
HOLIDAY_CODE_SHARE = 0.6  # Nov/Dec promo orders using HOLIDAY15 (else SAVE10)
SAVE10_SHARE = 0.5  # other non-first promo orders using SAVE10 (else SAVE5)
SAME_SELLER_GIVE_UP_ATTEMPT = 25  # redraw rounds before a same-seller line uses the catalog


@dataclass
class OrderState:
    customer_idx: np.ndarray
    time: np.ndarray
    is_first: np.ndarray
    scenario: np.ndarray
    session_group: (
        np.ndarray
    )  # orders sharing a checkout session have the same group (= anchor position)
    # lines
    line_order: np.ndarray
    line_product: np.ndarray
    line_seller: np.ndarray
    quantity: np.ndarray
    unit_cents: np.ndarray
    unit_cost_cents: np.ndarray
    line_discount: np.ndarray
    line_total: np.ndarray
    # order-level money
    subtotal: np.ndarray
    discount: np.ndarray
    merch_net: np.ndarray
    shipping_fee: np.ndarray
    tax: np.ndarray
    total: np.ndarray
    promo_code: np.ndarray  # object array, None = no promo
    shipping_method: np.ndarray  # codes into config shipment method names

    @property
    def n(self) -> int:
        return int(self.time.size)


def build_orders(
    ctx: GenerationContext, customers: CustomerState, products: ProductState
) -> OrderState:
    rng = ctx.rng("orders")
    attr = ctx.a.attribution
    tl = ctx.timeline

    # Same-session follow-up orders add to the total, so plan the base orders below target
    base_target = round(
        ctx.profile.target_orders
        / (1.0 + attr.attributed_order_share * attr.multi_order_session_share)
    )
    sched = build_order_schedule(ctx, customers, base_target)
    n_base = sched.order_time.size

    scenario = np.full(n_base, ATTRIBUTED, dtype=np.int8)
    unattributed = rng.random(n_base) >= attr.attributed_order_share
    codes = np.asarray([SCENARIO_CODES[k] for k in attr.unattributed_scenarios], dtype=np.int8)
    scenario[unattributed] = codes[
        categorical(rng, attr.unattributed_scenarios, int(unattributed.sum()))
    ]

    # Follow-up orders: a second checkout in the same session, 2-12 minutes later
    anchor = np.flatnonzero(
        (scenario == ATTRIBUTED) & (rng.random(n_base) < attr.multi_order_session_share)
    )
    follow_time = sched.order_time[anchor] + rng.uniform(2.0, 12.0, anchor.size) * MINUTE
    keep = follow_time < tl.snapshot - MINUTE
    anchor, follow_time = anchor[keep], follow_time[keep]

    customer_idx = np.concatenate([sched.customer_idx, sched.customer_idx[anchor]])
    time = np.concatenate([sched.order_time, follow_time])
    is_first = np.concatenate([sched.is_first, np.zeros(anchor.size, bool)])
    scenario = np.concatenate([scenario, np.full(anchor.size, ATTRIBUTED, np.int8)])
    group_raw = np.concatenate([np.arange(n_base), anchor])

    order = np.lexsort((np.arange(time.size), time))  # by time, stable on construction order
    pos_of_raw = np.empty_like(order)
    pos_of_raw[order] = np.arange(order.size)
    customer_idx, time, is_first, scenario = (
        customer_idx[order],
        time[order],
        is_first[order],
        scenario[order],
    )
    session_group = pos_of_raw[group_raw[order]]

    lines = _build_lines(ctx, time, products)
    return _price(ctx, customer_idx, time, is_first, scenario, session_group, products, *lines)


def _sample_global(rng: np.random.Generator, cum: np.ndarray, n: int) -> np.ndarray:
    idx: np.ndarray = np.searchsorted(cum, rng.random(n) * cum[-1], side="right") - 1
    return idx


def _sample_within_seller(
    rng: np.random.Generator, cum: np.ndarray, products: ProductState, seller: np.ndarray
) -> np.ndarray:
    """Popularity-weighted draw among each given seller's own products."""
    lo, hi = cum[products.seller_start[seller]], cum[products.seller_end[seller]]
    idx: np.ndarray = (
        np.searchsorted(cum, lo + rng.random(seller.size) * (hi - lo), side="right") - 1
    )
    return idx


def _build_lines(
    ctx: GenerationContext, order_time: np.ndarray, products: ProductState
) -> tuple[np.ndarray, ...]:
    rng = ctx.rng("items")
    cfg = ctx.a.orders
    n_orders = order_time.size
    n_items = 1 + rng.poisson(cfg.items_per_order_poisson_lambda, n_orders)
    line_order = np.repeat(np.arange(n_orders), n_items)
    first_line = np.concatenate([[0], np.cumsum(n_items)[:-1]])
    t = order_time[line_order]
    cum = np.concatenate([[0.0], np.cumsum(products.popularity)])
    listed_early = np.flatnonzero(products.created <= 0.0)
    cum_early = np.concatenate([[0.0], np.cumsum(products.popularity[listed_early])])

    # 1) First item of each order: any product already listed at order time
    first = _sample_global(rng, cum, n_orders)
    for _ in range(30):
        bad = np.flatnonzero(products.created[first] > order_time)
        if bad.size == 0:
            break
        first[bad] = _sample_global(rng, cum, bad.size)
    bad = np.flatnonzero(products.created[first] > order_time)
    first[bad] = listed_early[_sample_global(rng, cum_early, bad.size)]

    # 2) Extra items: from the first item's seller with probability same_seller_item_share,
    #    otherwise from the whole catalog. Invalid draws (not yet listed, or a duplicate
    #    product in the same order) are redrawn from the same source. A same-seller line falls
    #    back to the catalog only when that seller has no other eligible product.
    prod = np.empty(line_order.size, dtype=np.int64)
    prod[first_line] = first
    extra = np.ones(line_order.size, bool)
    extra[first_line] = False
    seller_of_first = products.seller_idx[first][line_order]
    same = extra & (rng.random(line_order.size) < cfg.same_seller_item_share)
    other = extra & ~same
    prod[same] = _sample_within_seller(rng, cum, products, seller_of_first[same])
    prod[other] = _sample_global(rng, cum, int(other.sum()))
    for attempt in range(40):
        key = line_order * products.created.size + prod
        invalid = extra & ((products.created[prod] > t) | pd.Series(key).duplicated().to_numpy())
        if not invalid.any():
            break
        if attempt == SAME_SELLER_GIVE_UP_ATTEMPT:  # seller cannot supply another eligible product
            same &= ~invalid
        redo_same, redo_other = invalid & same, invalid & ~same
        prod[redo_same] = _sample_within_seller(rng, cum, products, seller_of_first[redo_same])
        prod[redo_other] = _sample_global(rng, cum, int(redo_other.sum()))
    late = np.flatnonzero(products.created[prod] > t)
    prod[late] = listed_early[_sample_global(rng, cum_early, late.size)]

    quantity = np.minimum(
        1 + rng.poisson(cfg.quantity_extra_poisson_lambda, line_order.size), cfg.max_quantity
    )
    # Merge any remaining duplicates (rare) and add up their quantities
    df = pd.DataFrame({"o": line_order, "p": prod, "q": quantity})
    merged = df.groupby(["o", "p"], sort=False, as_index=False)["q"].sum()
    merged["q"] = merged["q"].clip(upper=cfg.max_quantity)
    return (
        merged["o"].to_numpy(np.int64),
        merged["p"].to_numpy(np.int64),
        merged["q"].to_numpy(np.int64),
    )


def _price(
    ctx: GenerationContext,
    customer_idx: np.ndarray,
    time: np.ndarray,
    is_first: np.ndarray,
    scenario: np.ndarray,
    session_group: np.ndarray,
    products: ProductState,
    line_order: np.ndarray,
    line_product: np.ndarray,
    quantity: np.ndarray,
) -> OrderState:
    rng = ctx.rng("discounts")
    a = ctx.a
    n = time.size
    tl = ctx.timeline

    # Historical price snapshot: current list price deflated by annual inflation
    age_years = (tl.snapshot - time[line_order]) / 365.25
    factor = 1.0 - a.orders.annual_price_inflation * age_years
    unit = np.maximum(np.rint(products.list_cents[line_product] * factor).astype(np.int64), 1)
    unit_cost = np.maximum(np.floor(products.cost_cents[line_product] * factor).astype(np.int64), 1)
    gross = unit * quantity

    # Seller markdowns (line level)
    md_mask = rng.random(line_order.size) < a.discounts.seller_markdown_rate
    depth = rng.uniform(*a.discounts.markdown_depth_range, line_order.size)
    markdown = np.where(md_mask, pct_of_cents(gross, depth), 0)
    after_md = gross - markdown

    # Order-level promo codes; holiday months and first orders use promos more often
    month = tl.to_timestamps(time).dt.month.to_numpy()
    holiday = np.isin(month, a.discounts.holiday_months)
    mult = np.where(holiday, a.discounts.holiday_promo_multiplier, 1.0) * np.where(
        is_first, a.discounts.first_order_promo_multiplier, 1.0
    )
    p_promo = np.clip(a.orders.promo_usage_rate * mult / mult.mean(), 0.0, 1.0)
    has_promo = rng.random(n) < p_promo
    r = rng.random(n)
    code = np.where(
        is_first,
        "WELCOME10",
        np.where(
            holiday,
            np.where(r < HOLIDAY_CODE_SHARE, "HOLIDAY15", "SAVE10"),
            np.where(r < SAVE10_SHARE, "SAVE10", "SAVE5"),
        ),
    )
    promo_code = np.where(has_promo, code, None).astype(object)
    pct = np.zeros(n)
    for name, value in a.discounts.promo_codes.items():
        pct[promo_code == name] = value

    order_after_md = np.bincount(line_order, weights=after_md, minlength=n).astype(np.int64)
    promo_total = pct_of_cents(order_after_md, pct)
    share = np.divide(
        after_md,
        order_after_md[line_order],
        out=np.zeros(after_md.size),
        where=order_after_md[line_order] > 0,
    )
    alloc = np.floor(promo_total[line_order] * share).astype(np.int64)
    remainder = promo_total - np.bincount(line_order, weights=alloc, minlength=n).astype(np.int64)
    # Give the rounding remainder to the largest line of each order
    rank = np.lexsort((-after_md, line_order))
    first_of_order = rank[np.r_[True, line_order[rank][1:] != line_order[rank][:-1]]]
    alloc[first_of_order] += remainder[line_order[first_of_order]]

    line_discount = markdown + alloc
    line_total = gross - line_discount

    subtotal = np.bincount(line_order, weights=gross, minlength=n).astype(np.int64)
    discount = np.bincount(line_order, weights=line_discount, minlength=n).astype(np.int64)
    merch_net = subtotal - discount

    methods = a.shipments.methods
    method_code = categorical(rng, {k: m.share for k, m in methods.items()}, n)
    fee = np.asarray([round(m.fee * 100) for m in methods.values()], dtype=np.int64)[method_code]
    threshold = np.asarray(
        [np.inf if m.free_threshold is None else m.free_threshold * 100 for m in methods.values()]
    )[method_code]
    shipping_fee = np.where(merch_net >= threshold, 0, fee)
    tax = round_half_up(merch_net, a.orders.tax_rate)
    total = merch_net + shipping_fee + tax

    return OrderState(
        customer_idx=customer_idx,
        time=time,
        is_first=is_first,
        scenario=scenario,
        session_group=session_group,
        line_order=line_order,
        line_product=line_product,
        line_seller=products.seller_idx[line_product],
        quantity=quantity,
        unit_cents=unit,
        unit_cost_cents=unit_cost,
        line_discount=line_discount,
        line_total=line_total,
        subtotal=subtotal,
        discount=discount,
        merch_net=merch_net,
        shipping_fee=shipping_fee,
        tax=tax,
        total=total,
        promo_code=promo_code,
        shipping_method=method_code,
    )
