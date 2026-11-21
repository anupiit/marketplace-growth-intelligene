"""Categories, sellers (with latent quality) and products."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from mgip.generation.context import GenerationContext
from mgip.generation.money import cents_to_float, to_cents
from mgip.generation.timeline import categorical
from mgip.generation.vocab import PRODUCT_ADJECTIVES


@dataclass(frozen=True)
class CategoryState:
    frame: pd.DataFrame
    leaf_ids: np.ndarray  # category_id of each leaf (subcategory)
    leaf_parent: np.ndarray  # index of the top-level category for each leaf
    leaf_return_mult: np.ndarray
    leaf_price_lo: np.ndarray
    leaf_price_hi: np.ndarray
    leaf_names: np.ndarray
    top_ids: np.ndarray


def build_categories(ctx: GenerationContext) -> CategoryState:
    cats = ctx.config.categories
    n_top = len(cats)
    rows: list[dict[str, object]] = []
    for i, c in enumerate(cats):
        rows.append(
            {
                "category_id": i + 1,
                "category_name": c.name,
                "parent_category_id": None,
                "commission_rate": c.commission_rate,
            }
        )
    leaf_ids, leaf_parent, names = [], [], []
    next_id = n_top + 1
    for i, c in enumerate(cats):
        for sub in c.subcategories:
            rows.append(
                {
                    "category_id": next_id,
                    "category_name": sub,
                    "parent_category_id": i + 1,
                    "commission_rate": c.commission_rate,
                }
            )
            leaf_ids.append(next_id)
            leaf_parent.append(i)
            names.append(sub)
            next_id += 1
    frame = pd.DataFrame(rows)
    frame["parent_category_id"] = frame["parent_category_id"].astype("Int32")
    frame["category_id"] = frame["category_id"].astype("int32")
    parent = np.asarray(leaf_parent)
    return CategoryState(
        frame=frame,
        leaf_ids=np.asarray(leaf_ids, dtype=np.int32),
        leaf_parent=parent,
        leaf_return_mult=np.asarray([cats[p].return_multiplier for p in parent]),
        leaf_price_lo=np.asarray([cats[p].price_range[0] for p in parent]),
        leaf_price_hi=np.asarray([cats[p].price_range[1] for p in parent]),
        leaf_names=np.asarray(names, dtype=object),
        top_ids=np.arange(1, n_top + 1, dtype=np.int32),
    )


@dataclass(frozen=True)
class SellerState:
    frame: pd.DataFrame
    quality: np.ndarray  # latent reliability in (0, 1); never written to core tables
    size: np.ndarray  # latent demand weight
    onboarded: np.ndarray  # day offsets (negative = before window)
    primary_top: np.ndarray  # index of the primary top-level category


def build_sellers(ctx: GenerationContext, cats: CategoryState) -> SellerState:
    rng = ctx.rng("sellers")
    cfg = ctx.a.sellers
    n = ctx.profile.sellers
    quality = rng.beta(cfg.quality_beta.alpha, cfg.quality_beta.beta, n)
    size = rng.lognormal(0.0, cfg.size_lognormal_sigma, n)

    # Tiers follow quality with noise: gold = top share, then silver, then bronze
    score = quality + rng.normal(0.0, cfg.tier_quality_noise_sd, n)
    order = np.argsort(-score, kind="stable")
    tier = np.empty(n, dtype=object)
    n_gold = round(n * cfg.tiers["gold"])
    n_silver = round(n * cfg.tiers["silver"])
    tier[order[:n_gold]] = "gold"
    tier[order[n_gold : n_gold + n_silver]] = "silver"
    tier[order[n_gold + n_silver :]] = "bronze"

    pre = rng.random(n) < cfg.pre_window_share
    onboarded = np.where(
        pre,
        -rng.uniform(1.0, 730.0, n),
        ctx.timeline.sample(rng, 0.0, ctx.timeline.snapshot * 0.9, n),
    )
    primary_top = rng.integers(0, len(cats.top_ids), n)
    region_codes = categorical(rng, ctx.a.customers.regions, n)
    regions = np.asarray(list(ctx.a.customers.regions), dtype=object)[region_codes]
    names = rng.choice(ctx.pools.seller_names, size=n, replace=False)

    frame = pd.DataFrame(
        {
            "seller_id": np.arange(1, n + 1, dtype=np.int64),
            "seller_name": names,
            "onboarded_ts": ctx.timeline.to_timestamps(onboarded),
            "country": ctx.a.customers.country,
            "region": regions,
            "seller_tier": tier,
            "primary_category_id": cats.top_ids[primary_top],
        }
    )
    return SellerState(frame, quality, size, onboarded, primary_top)


@dataclass(frozen=True)
class ProductState:
    frame: pd.DataFrame
    seller_idx: np.ndarray
    leaf_idx: np.ndarray
    list_cents: np.ndarray
    cost_cents: np.ndarray
    created: np.ndarray  # day offsets
    popularity: np.ndarray
    seller_start: np.ndarray  # first product index of each seller (products are grouped by seller)
    seller_end: np.ndarray


def build_products(
    ctx: GenerationContext, cats: CategoryState, sellers: SellerState
) -> ProductState:
    rng = ctx.rng("products")
    cfg = ctx.a.products
    n_s, n_p = ctx.profile.sellers, ctx.profile.products

    # Every seller gets >= 1 product. The rest are allocated by seller size.
    extra = rng.multinomial(n_p - n_s, sellers.size / sellers.size.sum())
    counts = 1 + extra
    seller_idx = np.repeat(np.arange(n_s), counts)
    seller_end = np.cumsum(counts)
    seller_start = seller_end - counts

    # Category: mostly a leaf under the seller's primary top-level category
    n_leaf = len(cats.leaf_ids)
    any_leaf = rng.integers(0, n_leaf, n_p)
    primary_top = sellers.primary_top[seller_idx]
    leaves_by_top = [np.flatnonzero(cats.leaf_parent == t) for t in range(len(cats.top_ids))]
    sizes = np.asarray([len(x) for x in leaves_by_top])
    pick = (rng.random(n_p) * sizes[primary_top]).astype(np.int64)
    primary_leaf = np.asarray([leaves_by_top[t][k] for t, k in zip(primary_top, pick, strict=True)])
    leaf_idx = np.where(rng.random(n_p) < cfg.primary_category_share, primary_leaf, any_leaf)

    # Price: lognormal around the geometric mean of the category range, clipped to range
    lo, hi = cats.leaf_price_lo[leaf_idx], cats.leaf_price_hi[leaf_idx]
    mu = (np.log(lo) + np.log(hi)) / 2.0
    sigma = (np.log(hi) - np.log(lo)) / 5.0
    price = np.clip(rng.lognormal(mu, sigma), lo, hi)
    charm = (rng.random(n_p) < cfg.charm_pricing_share) & (np.floor(price) + 0.99 <= hi)
    price = np.where(charm, np.floor(price) + 0.99, np.round(price, 2))
    list_cents = np.maximum(to_cents(price), 100)
    ratio = rng.uniform(cfg.cost_ratio_range[0], cfg.cost_ratio_range[1], n_p)
    cost_cents = np.maximum(np.floor(list_cents * ratio).astype(np.int64), 1)

    # Listing time: after the seller onboards, mostly before the window for established sellers
    onboard = sellers.onboarded[seller_idx]
    pre_window = (onboard < 0) & (rng.random(n_p) < cfg.pre_window_share)
    in_window = ctx.timeline.sample(rng, np.maximum(onboard, 0.0), ctx.timeline.snapshot - 1.0)
    pre_time = onboard + rng.random(n_p) * (0.0 - onboard)
    created = np.where(pre_window, pre_time, in_window)
    created = np.maximum(created, onboard + 1.0 / 1440.0)  # strictly after onboarding

    # Seller size already sets how many products a seller lists, so product popularity must
    # not multiply by size again (that would make seller demand scale with size^2)
    popularity = rng.lognormal(0.0, cfg.popularity_lognormal_sigma, n_p)
    weight_g = np.clip(rng.lognormal(np.log(700), 0.9, n_p), 30, 30_000).astype(np.int32)

    # Names: each seller sells 1-3 brands
    brand_pool = ctx.pools.brands
    seller_brands = rng.integers(0, len(brand_pool), (n_s, 3))
    brand = brand_pool[seller_brands[seller_idx, rng.integers(0, 3, n_p)]]
    adjective = rng.choice(np.asarray(PRODUCT_ADJECTIVES, dtype=object), n_p)
    model_no = rng.integers(100, 999, n_p)
    noun = np.asarray([s.replace("_", " ").title() for s in cats.leaf_names], dtype=object)[
        leaf_idx
    ]
    names = [
        f"{b} {a} {n} {m}" for b, a, n, m in zip(brand, adjective, noun, model_no, strict=True)
    ]

    frame = pd.DataFrame(
        {
            "product_id": np.arange(1, n_p + 1, dtype=np.int64),
            "seller_id": (seller_idx + 1).astype(np.int64),
            "category_id": cats.leaf_ids[leaf_idx],
            "product_name": names,
            "brand": brand,
            "list_price": cents_to_float(list_cents),
            "unit_cost": cents_to_float(cost_cents),
            "weight_g": weight_g,
            "created_ts": ctx.timeline.to_timestamps(created),
            "is_active": rng.random(n_p) >= cfg.inactive_share,
        }
    )
    return ProductState(
        frame,
        seller_idx,
        leaf_idx,
        list_cents,
        cost_cents,
        created,
        popularity,
        seller_start,
        seller_end,
    )
