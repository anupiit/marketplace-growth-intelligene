"""Returns and reviews (verified and unverified)."""

from __future__ import annotations

from dataclasses import dataclass
from statistics import NormalDist

import numpy as np
import pandas as pd

from mgip.generation.catalog import CategoryState, ProductState, SellerState
from mgip.generation.context import GenerationContext
from mgip.generation.customers import CustomerState
from mgip.generation.fulfillment import FulfillmentResult
from mgip.generation.money import cents_to_float, pct_of_cents
from mgip.generation.orders import OrderState
from mgip.generation.schema import CURRENT_LIFECYCLE_VERSION
from mgip.generation.timeline import categorical, truncated_exponential, weighted_prefix_sample
from mgip.generation.vocab import LATE_TEXT, NEGATIVE_TEXT, NEUTRAL_TEXT, POSITIVE_TEXT, RETURN_TEXT

STAGES = ("requested", "approved", "received", "refunded")
APPROVED_STAGE = STAGES.index("approved")  # also the decision stage of a rejection
RECEIVED_STAGE = STAGES.index("received")
REFUNDED_STAGE = STAGES.index("refunded")
POSITIVE_MIN_RATING = 4  # review text sentiment: >= 4 positive, == 3 neutral, else negative
NEUTRAL_RATING = 3
FILLER_SENTENCE_SHARE = 0.3  # texts that append a generic filler sentence


@dataclass(frozen=True)
class ReturnResult:
    frame: pd.DataFrame
    line_return_reason: np.ndarray  # object per line, None if no (non-rejected) return


def build_returns(
    ctx: GenerationContext,
    orders: OrderState,
    products: ProductState,
    sellers: SellerState,
    cats: CategoryState,
    ful: FulfillmentResult,
) -> ReturnResult:
    rng = ctx.rng("returns")
    cfg = ctx.a.returns
    snap = ctx.timeline.snapshot
    window = ctx.rules.return_window_days
    n_lines = orders.line_order.size

    delivered = ~np.isnan(ful.line_delivered)
    q = sellers.quality[orders.line_seller]
    mean_fault = 1.0 - ctx.a.sellers.quality_beta.mean  # E[1 - q]
    rel_fault = (1.0 - q) / mean_fault
    seller_mult = (1.0 - cfg.seller_quality_effect) + cfg.seller_quality_effect * rel_fault
    cat_mult = cats.leaf_return_mult[products.leaf_idx[orders.line_product]]
    p = np.clip(cfg.return_rate_base * cat_mult * seller_mult, 0.0, 0.95)
    requested = ful.line_delivered + np.maximum(
        truncated_exponential(rng, cfg.request_delay_mean_days, float(window), n_lines), 0.02
    )
    is_return = delivered & (rng.random(n_lines) < p) & (requested <= snap)
    lines = np.flatnonzero(is_return)
    k = lines.size

    # Reasons: low-quality sellers shift mass to seller-fault reasons
    reasons = list(cfg.reasons)
    fault = set(ctx.rules.seller_fault_return_reasons)
    base_w = np.asarray([cfg.reasons[r] for r in reasons])
    is_fault = np.asarray([r in fault for r in reasons])
    boost = rel_fault[lines] ** cfg.seller_fault_quality_exponent
    w = np.tile(base_w, (k, 1))
    w[:, is_fault] *= boost[:, None]
    w /= w.sum(axis=1, keepdims=True)
    reason_code = (
        (rng.random(k)[:, None] > np.cumsum(w, axis=1)).sum(axis=1).clip(0, len(reasons) - 1)
    )
    reason = np.asarray(reasons, dtype=object)[reason_code]

    # Terminal outcome per config, then the stage actually reached by the snapshot
    terminal = np.asarray(list(cfg.statuses), dtype=object)[categorical(rng, cfg.statuses, k)]
    # Authorization-first lifecycle: request -> decision (approve | reject) -> receipt -> refund.
    # Delays come from config (same draws, in the same order, as the pre-0.2.0 constants).
    lc = cfg.effective_lifecycle
    t_req = requested[lines]
    t_appr = t_req + lc.request_to_decision.sample(rng, k)  # approval OR rejection time
    t_recv = t_appr + lc.approval_to_receipt.sample(rng, k)
    t_ref = t_recv + lc.receipt_to_refund.sample(rng, k)
    reached = np.where(
        t_ref <= snap, 3, np.where(t_recv <= snap, 2, np.where(t_appr <= snap, 1, 0))
    )
    target_stage = np.select(
        [
            terminal == "refunded",
            terminal == "received",
            terminal == "approved",
            terminal == "rejected",
        ],
        [3, 2, 1, 1],
        default=0,
    )
    stage = np.minimum(reached, target_stage)
    status = np.asarray(STAGES, dtype=object)[stage]
    status = np.where((terminal == "rejected") & (stage == 1), "rejected", status)
    received = np.where(stage >= RECEIVED_STAGE, t_recv, np.nan)
    # Snapshot censoring: an event is emitted only if its stage was reached by the snapshot
    # (stage is already capped by `reached`), so no emitted timestamp lies after the snapshot.
    is_rejected = status == "rejected"
    approved = np.where((stage >= APPROVED_STAGE) & ~is_rejected, t_appr, np.nan)
    rejected = np.where(is_rejected, t_appr, np.nan)
    refunded = np.where(stage >= REFUNDED_STAGE, t_ref, np.nan)

    line_total = orders.line_total[lines]
    partial = rng.random(k) < cfg.partial_refund_share
    refund_cents = np.where(partial, pct_of_cents(line_total, rng.uniform(0.5, 0.9, k)), line_total)
    refund = np.where(status == "refunded", cents_to_float(np.maximum(refund_cents, 1)), np.nan)

    order = np.lexsort((lines, t_req))
    frame = pd.DataFrame(
        {
            "return_id": np.arange(1, k + 1, dtype=np.int64),
            "order_item_id": lines[order] + 1,
            "requested_ts": ctx.timeline.to_timestamps(t_req[order]),
            "return_reason": reason[order],
            "return_status": status[order],
            "refund_amount": refund[order],
            "received_ts": ctx.timeline.to_timestamps(received[order]),
            "approved_ts": ctx.timeline.to_timestamps(approved[order]),
            "rejected_ts": ctx.timeline.to_timestamps(rejected[order]),
            "refunded_ts": ctx.timeline.to_timestamps(refunded[order]),
            "lifecycle_version": np.full(k, CURRENT_LIFECYCLE_VERSION, dtype=np.int16),
        }
    )
    line_reason = np.full(n_lines, None, dtype=object)
    not_rejected = status != "rejected"
    line_reason[lines[not_rejected]] = reason[not_rejected]
    return ReturnResult(frame, line_reason)


def build_reviews(
    ctx: GenerationContext,
    orders: OrderState,
    products: ProductState,
    sellers: SellerState,
    customers: CustomerState,
    ful: FulfillmentResult,
    returns: ReturnResult,
) -> pd.DataFrame:
    rng = ctx.rng("reviews")
    cfg = ctx.a.reviews
    adj = cfg.rating_adjustments
    snap = ctx.timeline.snapshot
    n_lines = orders.line_order.size
    fault = set(ctx.rules.seller_fault_return_reasons)

    delivered = ~np.isnan(ful.line_delivered)
    has_return = returns.line_return_reason != None  # noqa: E711
    fault_return = np.asarray([r in fault for r in returns.line_return_reason]) & has_return
    other_return = has_return & ~fault_return
    bad = ful.line_late | has_return
    w = np.where(bad, cfg.negative_experience_review_boost, 1.0)
    p = np.clip(cfg.verified_review_rate * w / w[delivered].mean(), 0.0, 1.0)
    delay = truncated_exponential(rng, cfg.delay_mean_days, cfg.max_days_after_delivery, n_lines)
    when = ful.line_delivered + np.maximum(delay, 1.0 / 24.0)
    chosen = np.flatnonzero(delivered & (rng.random(n_lines) < p) & (when <= snap))

    q = sellers.quality[orders.line_seller[chosen]]
    shift = (
        adj.late_delivery * ful.line_late[chosen]
        + adj.seller_fault_return * fault_return[chosen]
        + adj.other_return * other_return[chosen]
        + adj.seller_quality_slope * (q - ctx.a.sellers.quality_beta.mean)
    )
    # Centre the shift so the overall rating mix follows the configured baseline distribution.
    # Experience/seller effects move ratings relative to each other, not the platform.
    shift = shift - shift.mean() if shift.size else shift
    rating = _ordinal_ratings(rng, cfg.rating_distribution, shift)
    verified = pd.DataFrame(
        {
            "order_item_pos": chosen,
            "customer_idx": orders.customer_idx[orders.line_order[chosen]],
            "seller_idx": orders.line_seller[chosen],
            "product_idx": orders.line_product[chosen],
            "rating": rating,
            "t": when[chosen],
            "late": ful.line_late[chosen],
            "returned": has_return[chosen],
        }
    )

    # Unverified reviews: not tied to an order line. Product is drawn by popularity, the
    # customer must already be registered, and the review comes after the product is listed.
    u_rng = ctx.rng("unverified_reviews")
    n_u = round(cfg.unverified_reviews_per_1k_lines * n_lines / 1000.0)
    cum = np.concatenate([[0.0], np.cumsum(products.popularity)])
    prod = np.searchsorted(cum, u_rng.random(n_u) * cum[-1], side="right") - 1
    lo = np.maximum(products.created[prod], 0.0)
    t_u = lo + u_rng.random(n_u) * (snap - 1e-6 - lo)
    pos = weighted_prefix_sample(u_rng, customers.signup_sorted, customers.cum_weight, t_u)
    ok = pos >= 0
    cust_u = customers.by_signup[np.maximum(pos, 0)]
    unverified = pd.DataFrame(
        {
            "order_item_pos": -1,
            "customer_idx": cust_u[ok],
            "seller_idx": products.seller_idx[prod[ok]],
            "product_idx": prod[ok],
            "rating": _ordinal_ratings(u_rng, cfg.rating_distribution, np.zeros(int(ok.sum()))),
            "t": t_u[ok],
            "late": False,
            "returned": False,
        }
    )

    allr = pd.concat([verified, unverified], ignore_index=True)
    allr = allr.sort_values(["t", "order_item_pos", "product_idx"], kind="stable").reset_index(
        drop=True
    )
    t_rng = ctx.rng("text")
    text = _review_text(t_rng, allr, ctx.pools.filler_sentences, cfg.review_text_rate)
    item = allr["order_item_pos"].to_numpy()
    order_item_id = pd.array(np.where(item >= 0, item + 1, 0), dtype="Int64")
    order_item_id[item < 0] = pd.NA
    return pd.DataFrame(
        {
            "review_id": np.arange(1, len(allr) + 1, dtype=np.int64),
            "order_item_id": order_item_id,
            "customer_id": allr["customer_idx"].to_numpy(np.int64) + 1,
            "seller_id": allr["seller_idx"].to_numpy(np.int64) + 1,
            "product_id": allr["product_idx"].to_numpy(np.int64) + 1,
            "rating": allr["rating"].to_numpy(np.int16),
            "review_text": text,
            "review_ts": ctx.timeline.to_timestamps(allr["t"].to_numpy()),
            "verified_purchase": item >= 0,
        }
    )


def _ordinal_ratings(
    rng: np.random.Generator, dist: dict[str, float], shift: np.ndarray
) -> np.ndarray:
    """Latent z ~ N(shift, 1), cut at the baseline distribution's normal quantiles."""
    probs = np.asarray([dist[str(k)] for k in range(1, 6)])
    cuts = np.asarray([NormalDist().inv_cdf(c) for c in np.cumsum(probs)[:-1]])
    z = rng.standard_normal(shift.size) + shift
    ratings: np.ndarray = (1 + np.searchsorted(cuts, z, side="right")).astype(np.int16)
    return ratings


def _review_text(
    rng: np.random.Generator, reviews: pd.DataFrame, fillers: np.ndarray, rate: float
) -> np.ndarray:
    n = len(reviews)
    rating = reviews["rating"].to_numpy()
    pos = np.asarray(POSITIVE_TEXT, dtype=object)
    neu = np.asarray(NEUTRAL_TEXT, dtype=object)
    neg = np.asarray(NEGATIVE_TEXT, dtype=object)
    base = np.where(
        rating >= POSITIVE_MIN_RATING,
        pos[rng.integers(0, pos.size, n)],
        np.where(
            rating == NEUTRAL_RATING,
            neu[rng.integers(0, neu.size, n)],
            neg[rng.integers(0, neg.size, n)],
        ),
    )
    late = reviews["late"].to_numpy(bool)
    returned = reviews["returned"].to_numpy(bool)
    use_filler = rng.random(n) < FILLER_SENTENCE_SHARE
    filler = np.where(use_filler, fillers[rng.integers(0, fillers.size, n)], "")
    has_text = rng.random(n) < rate
    out = np.empty(n, dtype=object)
    for i in np.flatnonzero(has_text):
        parts = [base[i]]
        if late[i]:
            parts.append(LATE_TEXT)
        if returned[i]:
            parts.append(RETURN_TEXT)
        if filler[i]:
            parts.append(filler[i])
        out[i] = " ".join(parts)
    return out
