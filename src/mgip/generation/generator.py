"""Orchestrates entity generation into an in-memory :class:`GeneratedDataset`."""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from mgip.analytics.kpi_catalog import KpiCatalog, load_kpi_catalog
from mgip.generation.aftersales import build_returns, build_reviews
from mgip.generation.catalog import build_categories, build_products, build_sellers
from mgip.generation.config import GeneratorConfig, Profile, load_generation_config
from mgip.generation.context import GenerationContext
from mgip.generation.customers import build_customers
from mgip.generation.fulfillment import build_fulfillment
from mgip.generation.money import cents_to_float
from mgip.generation.orders import build_orders
from mgip.generation.schema import TABLE_ORDER
from mgip.generation.sessions import build_sessions

log = logging.getLogger(__name__)


@dataclass
class GeneratedDataset:
    tables: dict[str, pd.DataFrame]
    # Latent generator variables. Ground truth for evaluation only, never model features
    # and never loaded into core.
    truth: dict[str, pd.DataFrame]
    profile_name: str
    profile: Profile
    seed: int
    config: GeneratorConfig
    catalog: KpiCatalog
    snapshot_ts: pd.Timestamp
    timings: dict[str, float] = field(default_factory=dict)

    @property
    def row_counts(self) -> dict[str, int]:
        return {name: len(self.tables[name]) for name in TABLE_ORDER}


def generate(
    profile_name: str = "dev",
    seed: int = 42,
    config: GeneratorConfig | None = None,
    catalog: KpiCatalog | None = None,
    profile: Profile | None = None,
) -> GeneratedDataset:
    """Generate a full synthetic marketplace in memory.

    ``profile`` overrides the named profile's volumes (used by tests). The name is still
    recorded for traceability.
    """
    cfg = config or load_generation_config()
    cat = catalog or load_kpi_catalog()
    ctx = GenerationContext.create(cfg, profile_name, seed, cat, profile)
    timings: dict[str, float] = {}

    def step(name: str, t0: float) -> float:
        now = time.perf_counter()
        timings[name] = round(now - t0, 3)
        log.info("generated %-12s in %.2fs", name, now - t0)
        return now

    t = time.perf_counter()
    cats = build_categories(ctx)
    sellers = build_sellers(ctx, cats)
    products = build_products(ctx, cats, sellers)
    t = step("catalog", t)
    customers = build_customers(ctx)
    t = step("customers", t)
    orders = build_orders(ctx, customers, products)
    t = step("orders", t)
    sessions = build_sessions(ctx, customers, orders)
    t = step("sessions", t)
    ful = build_fulfillment(ctx, orders, sellers)
    t = step("fulfillment", t)
    returns = build_returns(ctx, orders, products, sellers, cats, ful)
    reviews = build_reviews(ctx, orders, products, sellers, customers, ful, returns)
    t = step("aftersales", t)

    tl = ctx.timeline
    orders_df = pd.DataFrame(
        {
            "order_id": np.arange(1, orders.n + 1, dtype=np.int64),
            "customer_id": orders.customer_idx.astype(np.int64) + 1,
            "session_id": sessions.order_session_id.to_numpy(),
            "order_ts": tl.to_timestamps(orders.time),
            "order_status": ful.order_status,
            "currency": cfg.currency,
            "items_subtotal": cents_to_float(orders.subtotal),
            "discount_amount": cents_to_float(orders.discount),
            "shipping_fee": cents_to_float(orders.shipping_fee),
            "tax_amount": cents_to_float(orders.tax),
            "total_amount": cents_to_float(orders.total),
            "promo_code": orders.promo_code,
            "cancelled_ts": tl.to_timestamps(ful.cancelled_time),
            "cancellation_reason": ful.cancel_reason,
        }
    )
    orders_df["session_id"] = orders_df["session_id"].astype("Int64")
    items_df = pd.DataFrame(
        {
            "order_item_id": np.arange(1, orders.line_order.size + 1, dtype=np.int64),
            "order_id": orders.line_order.astype(np.int64) + 1,
            "product_id": orders.line_product.astype(np.int64) + 1,
            "seller_id": orders.line_seller.astype(np.int64) + 1,
            "quantity": orders.quantity.astype(np.int16),
            "unit_price": cents_to_float(orders.unit_cents),
            "unit_cost_snapshot": cents_to_float(orders.unit_cost_cents),
            "discount_amount": cents_to_float(orders.line_discount),
            "line_total": cents_to_float(orders.line_total),
        }
    )

    tables = {
        "categories": cats.frame,
        "customers": customers.frame,
        "sellers": sellers.frame,
        "products": products.frame,
        "sessions": sessions.frame,
        "orders": orders_df,
        "order_items": items_df,
        "payments": ful.payments,
        "shipments": ful.shipments,
        "returns": returns.frame,
        "reviews": reviews,
    }
    truth = {
        "seller_latent": pd.DataFrame(
            {
                "seller_id": sellers.frame["seller_id"],
                "latent_quality": sellers.quality,
                "latent_size": sellers.size,
            }
        ),
        "customer_latent": pd.DataFrame(
            {
                "customer_id": customers.frame["customer_id"],
                "latent_purchase_rate": customers.rate,
                "latent_lifetime_days": customers.lifetime_days,
                "is_potential_buyer": customers.is_buyer,
            }
        ),
        "order_attribution_scenario": pd.DataFrame(
            {
                "order_id": orders_df["order_id"],
                "generated_scenario": pd.Categorical.from_codes(
                    sessions.scenario.astype(np.int64),
                    categories=pd.Index(
                        ["attributed", "no_session", "outside_window", "customer_mismatch"]
                    ),
                ),
            }
        ),
    }
    step("assemble", t)
    return GeneratedDataset(
        tables=tables,
        truth=truth,
        profile_name=profile_name,
        profile=ctx.profile,
        seed=seed,
        config=cfg,
        catalog=cat,
        snapshot_ts=tl.start + pd.Timedelta(days=tl.n_days),
        timings=timings,
    )
