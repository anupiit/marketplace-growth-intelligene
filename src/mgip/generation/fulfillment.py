"""Payments, shipments, cancellations and order status, all as observed at the snapshot.

Seller quality q drives:
  * handling time: lognormal with median best + penalty * (1 - q)^2 hours. Shipping after
    ``seller_handling_sla_days`` is a seller defect (KPI catalog);
  * out_of_stock cancellations: hazard proportional to the order's mean (1 - q)^2;
  * delivery_too_slow cancellations: customers cancel orders where nothing shipped after
    ``customer_cancel_slow_after_days``, which mostly happens with slow sellers.
Cancellations are whole-order and always happen before anything ships (KPI catalog: whole-order
cancellation only). Cancelled orders have no shipments.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from mgip.generation.catalog import SellerState
from mgip.generation.context import GenerationContext
from mgip.generation.money import cents_to_float
from mgip.generation.orders import OrderState
from mgip.generation.timeline import HOUR, MINUTE, categorical

COD = "cash_on_delivery"
BANK = "bank_transfer"

# Minor behavioural assumptions (named here, documented in docs/DATA_GENERATION.md)
RETRY_SAME_METHOD_SHARE = 0.6  # a recovered payment retries with the same method


@dataclass(frozen=True)
class FulfillmentResult:
    payments: pd.DataFrame
    shipments: pd.DataFrame
    order_status: np.ndarray
    cancelled: np.ndarray
    cancelled_time: np.ndarray
    cancel_reason: np.ndarray
    # line-level delivery facts for returns/reviews (index = line position)
    line_delivered: np.ndarray  # day offset or NaN (not delivered by the snapshot)
    line_late: np.ndarray  # delivered after promised date
    # shipment-level facts (index = shipment row)
    ship_order: np.ndarray
    ship_seller: np.ndarray


def build_fulfillment(
    ctx: GenerationContext, orders: OrderState, sellers: SellerState
) -> FulfillmentResult:
    a = ctx.a
    tl = ctx.timeline
    snap = tl.snapshot
    n = orders.n
    t = orders.time

    # ---------------------------------------------------------------- payments (attempts)
    p_rng = ctx.rng("payments")
    methods = list(a.payments.methods)
    method = np.asarray(methods, dtype=object)[categorical(p_rng, a.payments.methods, n)]
    is_cod = method == COD
    first_fail = ~is_cod & (p_rng.random(n) < a.payments.failure_rate)
    retried = first_fail & (p_rng.random(n) < a.payments.retry_success_share)
    pay_failed = first_fail & ~retried
    non_cod = [m for m in methods if m != COD]
    retry_method = np.where(
        p_rng.random(n) < RETRY_SAME_METHOD_SHARE,
        method,
        np.asarray(non_cod, dtype=object)[p_rng.integers(0, len(non_cod), n)],
    )
    final_method = np.where(retried, retry_method, method)
    # Attempts never fall after the snapshot (orders placed seconds before it pay "at" the snapshot)
    attempt1 = np.minimum(t + p_rng.uniform(5.0, 60.0, n) / 86_400.0, snap)
    attempt2 = np.minimum(t + p_rng.uniform(2.0, 15.0, n) * MINUTE, snap)
    success_attempt = np.where(retried, attempt2, attempt1)
    bank_delay = p_rng.lognormal(np.log(a.payments.bank_transfer_median_delay_hours), 0.8, n) * HOUR
    paid = np.where(
        final_method == BANK,
        success_attempt + bank_delay,
        success_attempt + p_rng.uniform(0.2, 3.0, n) * MINUTE,
    )
    paid[final_method == COD] = np.nan  # paid on delivery, set below
    inst_keys = np.asarray([int(k) for k in a.payments.credit_card_installments], dtype=np.int16)
    installments = np.where(
        final_method == "credit_card",
        inst_keys[categorical(p_rng, a.payments.credit_card_installments, n)],
        1,
    )

    # ---------------------------------------------------------------- shipments (order x seller)
    s_rng = ctx.rng("shipments")
    key = orders.line_order.astype(np.int64) * (sellers.quality.size + 1) + orders.line_seller
    uniq_key, ship_of_line = np.unique(key, return_inverse=True)
    ship_order = (uniq_key // (sellers.quality.size + 1)).astype(np.int64)
    ship_seller = (uniq_key % (sellers.quality.size + 1)).astype(np.int64)
    n_ship = uniq_key.size
    q = sellers.quality[ship_seller]
    h = a.shipments.handling
    handling_start = np.where(final_method[ship_order] == BANK, paid[ship_order], t[ship_order])
    median_h = h.best_median_hours + h.quality_penalty_hours * (1.0 - q) ** 2
    shipped = handling_start + s_rng.lognormal(np.log(median_h), h.sigma) * HOUR
    method_names = list(a.shipments.methods)
    m_code = orders.shipping_method[ship_order]
    promised_days = np.asarray([m.promised_days for m in a.shipments.methods.values()])[m_code]
    base_transit = np.asarray([m.base_transit_days for m in a.shipments.methods.values()])[m_code]
    carrier_names = list(a.shipments.carriers)
    c_code = categorical(s_rng, {k: c.share for k, c in a.shipments.carriers.items()}, n_ship)
    carrier_delay = np.asarray([c.extra_delay_mean_days for c in a.shipments.carriers.values()])[
        c_code
    ]
    shape = a.shipments.transit_gamma_shape
    transit = s_rng.gamma(shape, base_transit / shape) + s_rng.exponential(
        np.maximum(carrier_delay, 1e-9)
    )
    delivered = shipped + transit
    lost = s_rng.random(n_ship) < a.shipments.lost_rate
    promised_day = np.floor(t[ship_order]).astype(np.int64) + promised_days

    first_ship = np.full(n, np.inf)
    np.minimum.at(first_ship, ship_order, shipped)
    oos_hazard = np.zeros(n)
    np.add.at(oos_hazard, ship_order, (1.0 - q) ** 2)
    oos_hazard /= np.bincount(ship_order, minlength=n)

    # ---------------------------------------------------------------- cancellations
    c_rng = ctx.rng("cancellations")
    base = a.orders.cancellation_rate_base
    share = a.orders.cancellation_reasons
    reason = np.full(n, None, dtype=object)
    cancel_t = np.full(n, np.nan)

    reason[pay_failed] = "payment_failed"
    cancel_t[pay_failed] = np.minimum(
        attempt1[pay_failed] + c_rng.uniform(1.0, 30.0, int(pay_failed.sum())) * MINUTE, snap
    )
    open_ = reason == None  # noqa: E711  (object array comparison)

    def apply(name: str, prob: np.ndarray, when: np.ndarray) -> None:
        nonlocal open_
        hit = open_ & (c_rng.random(n) < prob) & (when < first_ship)
        reason[hit] = name
        cancel_t[hit] = when[hit]
        open_ = open_ & ~hit

    oos_p = base * share.get("out_of_stock", 0.0) * oos_hazard / max(oos_hazard.mean(), 1e-12)
    before_ship = t + 0.9 * (first_ship - t)
    apply("out_of_stock", oos_p, np.minimum(t + c_rng.uniform(2.0, 36.0, n) * HOUR, before_ship))
    # Customer-initiated cancellations happen before the first shipment by construction, so
    # the configured reason rates are realized rather than filtered away
    to_ship = first_ship - t
    apply(
        "customer_changed_mind",
        np.full(n, base * share.get("customer_changed_mind", 0.0)),
        t + c_rng.uniform(0.02, 0.95, n) * np.minimum(24.0 * HOUR, to_ship),
    )
    slow_after = a.orders.customer_cancel_slow_after_days
    slow = open_ & (first_ship - t > slow_after)
    target_slow = base * share.get("delivery_too_slow", 0.0) * n
    p_slow = np.where(slow, min(1.0, target_slow / max(int(slow.sum()), 1)), 0.0)
    slow_when = (
        t + slow_after + c_rng.random(n) * np.maximum(first_ship - t - slow_after, 0.0) * 0.9
    )
    apply("delivery_too_slow", p_slow, slow_when)
    apply(
        "other",
        np.full(n, base * share.get("other", 0.0)),
        t + c_rng.uniform(0.02, 0.95, n) * np.minimum(48.0 * HOUR, to_ship),
    )

    # Censoring: a cancellation after the snapshot has not happened yet
    future = cancel_t > snap
    reason[future] = None
    cancel_t[future] = np.nan
    cancelled = reason != None  # noqa: E711

    # ---------------------------------------------------------------- shipments as observed
    keep = ~cancelled[ship_order]
    shipped_obs = np.where(shipped <= snap, shipped, np.nan)
    delivered_ok = ~lost & (delivered <= snap) & ~np.isnan(shipped_obs)
    delivered_obs = np.where(delivered_ok, delivered, np.nan)
    declared_lost = (
        lost & ~np.isnan(shipped_obs) & (delivered + a.shipments.lost_declared_after_days <= snap)
    )
    status = np.where(
        np.isnan(shipped_obs),
        "label_created",
        np.where(delivered_ok, "delivered", np.where(declared_lost, "lost", "in_transit")),
    )

    # ---------------------------------------------------------------- order status at the snapshot
    shipped_any = np.zeros(n, bool)
    np.logical_or.at(shipped_any, ship_order, ~np.isnan(shipped_obs))
    all_delivered = np.ones(n, bool)
    np.logical_and.at(all_delivered, ship_order, delivered_ok)
    last_delivery = np.full(n, -np.inf)
    np.maximum.at(last_delivery, ship_order, np.where(delivered_ok, delivered, -np.inf))
    cod = final_method == COD
    paid_obs = np.where(cod, np.where(all_delivered, last_delivery, np.nan), paid)
    paid_obs = np.where(paid_obs <= snap, paid_obs, np.nan)
    awaiting_payment = ~cod & np.isnan(paid_obs)
    order_status = np.where(
        cancelled,
        "cancelled",
        np.where(
            awaiting_payment,
            "pending_payment",
            np.where(~shipped_any, "processing", np.where(all_delivered, "delivered", "shipped")),
        ),
    ).astype(object)

    # ---------------------------------------------------------------- payment rows
    total = cents_to_float(orders.total)
    fail_rows = np.flatnonzero(first_fail)
    final_rows = np.flatnonzero(~pay_failed)
    # A cancelled order is refunded only if money was captured before the cancellation
    captured_before_cancel = (
        ~cod & ~np.isnan(paid_obs) & (paid_obs <= np.nan_to_num(cancel_t, nan=np.inf))
    )
    paid_obs = np.where(cancelled & ~captured_before_cancel, np.nan, paid_obs)
    final_status = np.where(
        cancelled[final_rows],
        np.where(captured_before_cancel[final_rows], "refunded", "cancelled"),
        np.where(np.isnan(paid_obs[final_rows]), "pending", "succeeded"),
    )
    pay = pd.DataFrame(
        {
            "order_pos": np.concatenate([fail_rows, final_rows]),
            "payment_method": np.concatenate([method[fail_rows], final_method[final_rows]]),
            "payment_status": np.concatenate(
                [np.full(fail_rows.size, "failed", object), final_status]
            ),
            "amount": np.concatenate([total[fail_rows], total[final_rows]]),
            "installments": np.concatenate(
                [np.ones(fail_rows.size, np.int16), installments[final_rows]]
            ),
            "attempted": np.concatenate(
                [
                    attempt1[fail_rows],
                    np.where(cod[final_rows], t[final_rows], success_attempt[final_rows]),
                ]
            ),
            "paid": np.concatenate([np.full(fail_rows.size, np.nan), paid_obs[final_rows]]),
        }
    )
    pay = pay.sort_values(["attempted", "order_pos"], kind="stable").reset_index(drop=True)
    payments = pd.DataFrame(
        {
            "payment_id": np.arange(1, len(pay) + 1, dtype=np.int64),
            "order_id": pay["order_pos"].to_numpy(np.int64) + 1,
            "payment_method": pay["payment_method"].to_numpy(object),
            "payment_status": pay["payment_status"].to_numpy(object),
            "amount": pay["amount"].to_numpy(),
            "installments": pay["installments"].to_numpy(np.int16),
            "attempted_ts": tl.to_timestamps(pay["attempted"].to_numpy()),
            "paid_ts": tl.to_timestamps(pay["paid"].to_numpy()),
        }
    )

    # ---------------------------------------------------------------- shipment rows
    idx = np.flatnonzero(keep)
    shipments = pd.DataFrame(
        {
            "shipment_id": np.arange(1, idx.size + 1, dtype=np.int64),
            "order_id": ship_order[idx] + 1,
            "seller_id": ship_seller[idx] + 1,
            "carrier": np.asarray(carrier_names, dtype=object)[c_code[idx]],
            "shipping_method": np.asarray(method_names, dtype=object)[m_code[idx]],
            "shipped_ts": tl.to_timestamps(shipped_obs[idx]),
            "promised_delivery_date": tl.to_dates(promised_day[idx]),
            "delivered_ts": tl.to_timestamps(delivered_obs[idx]),
            "shipment_status": status[idx],
        }
    )

    line_ship = ship_of_line
    line_cancelled = cancelled[orders.line_order]
    line_delivered = np.where(line_cancelled, np.nan, delivered_obs[line_ship])
    line_late = ~np.isnan(line_delivered) & (np.floor(line_delivered) > promised_day[line_ship])
    return FulfillmentResult(
        payments,
        shipments,
        order_status,
        cancelled,
        cancel_t,
        reason,
        line_delivered,
        line_late,
        ship_order[idx],
        ship_seller[idx],
    )
