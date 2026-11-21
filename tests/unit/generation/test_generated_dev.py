"""Assertions on the real DEV profile. Mostly written independently of the quality module."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from mgip.analytics import attribution as attr
from mgip.generation.generator import GeneratedDataset
from mgip.generation.quality import QualityReport
from mgip.generation.schema import TABLES
from mgip.generation.writer import to_arrow


def cents(s: pd.Series) -> np.ndarray:
    return np.rint(s.to_numpy(dtype=float) * 100).astype(np.int64)


# ------------------------------------------------------------------ volumes
def test_dev_profile_volumes(dev_dataset: GeneratedDataset) -> None:
    n = dev_dataset.row_counts
    p = dev_dataset.profile
    assert (n["customers"], n["sellers"], n["products"]) == (p.customers, p.sellers, p.products)
    assert abs(n["orders"] / p.target_orders - 1) < 0.03
    assert 2.25 <= n["order_items"] / n["orders"] <= 2.55  # 1 + Poisson(1.4)
    expected_sessions = n["orders"] / p.target_session_conversion_rate
    assert abs(n["sessions"] / expected_sessions - 1) < 0.10
    assert n["shipments"] > n["orders"]  # multi-seller orders split into shipments
    assert n["payments"] >= n["orders"] * 0.99
    assert 0.05 < n["returns"] / n["order_items"] < 0.15
    assert 0.15 < n["reviews"] / n["order_items"] < 0.30
    assert all(v > 0 for v in n.values())


# ------------------------------------------------------------------ quality report
@pytest.mark.parametrize(
    "category",
    [
        "primary_key",
        "nullability",
        "foreign_key",
        "timestamp",
        "business",
        "attribution",
        "reviews",
        "seller_quality",
    ],
)
def test_quality_category_passes(dev_report: QualityReport, category: str) -> None:
    checks = dev_report.by_category(category)
    assert checks, f"no checks ran for {category}"
    failed = [(c.name, c.violations, c.detail) for c in checks if not c.passed]
    assert not failed, failed


# ------------------------------------------------------------------ keys, nullability, schema
def test_primary_keys_are_dense_unique_integers(dev_dataset: GeneratedDataset) -> None:
    for name, schema in TABLES.items():
        pk = dev_dataset.tables[name][schema.primary_key].to_numpy()
        assert np.array_equal(np.sort(pk), np.arange(1, len(pk) + 1)), name


def test_frames_convert_under_declared_schema(dev_dataset: GeneratedDataset) -> None:
    for name, schema in TABLES.items():
        table = to_arrow(dev_dataset.tables[name], schema)  # raises on NULL in NOT NULL columns
        assert table.num_rows == len(dev_dataset.tables[name])


def test_foreign_keys_direct(dev_dataset: GeneratedDataset) -> None:
    t = dev_dataset.tables
    assert t["orders"]["customer_id"].isin(t["customers"]["customer_id"]).all()
    assert t["order_items"]["order_id"].isin(t["orders"]["order_id"]).all()
    assert t["orders"]["session_id"].dropna().isin(t["sessions"]["session_id"]).all()
    assert t["returns"]["order_item_id"].isin(t["order_items"]["order_item_id"]).all()
    assert t["reviews"]["order_item_id"].dropna().isin(t["order_items"]["order_item_id"]).all()


def test_multiple_sellers_within_one_order(dev_dataset: GeneratedDataset) -> None:
    sellers_per_order = dev_dataset.tables["order_items"].groupby("order_id")["seller_id"].nunique()
    assert (sellers_per_order > 1).mean() > 0.2
    shipments_per_order = dev_dataset.tables["shipments"].groupby("order_id").size()
    multi = sellers_per_order[sellers_per_order > 1].index
    assert (shipments_per_order.reindex(multi).dropna() > 1).all()


# ------------------------------------------------------------------ timestamps
def test_nothing_happens_after_the_snapshot(dev_dataset: GeneratedDataset) -> None:
    for name, df in dev_dataset.tables.items():
        for col in df.columns:
            # Event timestamps only. promised_delivery_date is a (naive) date and may be in the future.
            if str(df[col].dtype).startswith("datetime64") and "UTC" in str(df[col].dtype):
                assert not (df[col] > dev_dataset.snapshot_ts).any(), f"{name}.{col}"


def test_fulfillment_timeline_is_ordered(dev_dataset: GeneratedDataset) -> None:
    t = dev_dataset.tables
    sh = t["shipments"].merge(t["orders"][["order_id", "order_ts"]], on="order_id")
    assert (sh["shipped_ts"].dropna() >= sh.loc[sh["shipped_ts"].notna(), "order_ts"]).all()
    both = sh.dropna(subset=["shipped_ts", "delivered_ts"])
    assert (both["delivered_ts"] >= both["shipped_ts"]).all()


def test_in_flight_states_exist_near_snapshot(dev_dataset: GeneratedDataset) -> None:
    status = dev_dataset.tables["orders"]["order_status"]
    assert {"delivered", "cancelled", "shipped"} <= set(status)
    assert dev_dataset.tables["shipments"]["delivered_ts"].isna().any()


# ------------------------------------------------------------------ business constraints
def test_order_money_reconciles(dev_dataset: GeneratedDataset) -> None:
    o, items = dev_dataset.tables["orders"], dev_dataset.tables["order_items"]
    gross = items["quantity"].to_numpy() * cents(items["unit_price"])
    assert np.array_equal(gross - cents(items["discount_amount"]), cents(items["line_total"]))
    sums = (
        pd.DataFrame({"o": items["order_id"], "d": cents(items["discount_amount"])})
        .groupby("o")["d"]
        .sum()
    )
    assert np.array_equal(sums.reindex(o["order_id"]).to_numpy(), cents(o["discount_amount"]))
    total = (
        cents(o["items_subtotal"])
        - cents(o["discount_amount"])
        + cents(o["shipping_fee"])
        + cents(o["tax_amount"])
    )
    assert np.array_equal(total, cents(o["total_amount"]))


def test_discount_patterns(dev_dataset: GeneratedDataset) -> None:
    o = dev_dataset.tables["orders"]
    assert 0.15 < o["promo_code"].notna().mean() < 0.30
    month = o["order_ts"].dt.month
    holiday = o.loc[month.isin([11, 12]), "promo_code"].notna().mean()
    other = o.loc[~month.isin([11, 12]), "promo_code"].notna().mean()
    assert holiday > other
    assert set(o.loc[month.isin([11, 12]), "promo_code"].dropna()) >= {"HOLIDAY15"}


def test_cancellation_patterns_follow_config(dev_dataset: GeneratedDataset) -> None:
    o = dev_dataset.tables["orders"]
    cfg = dev_dataset.config.assumptions.orders
    assert abs(o["order_status"].eq("cancelled").mean() - cfg.cancellation_rate_base) < 0.01
    shares = o["cancellation_reason"].value_counts(normalize=True)
    for reason, share in cfg.cancellation_reasons.items():
        assert abs(shares.get(reason, 0.0) - share) < 0.08, reason
    cancelled = o.loc[o["order_status"].eq("cancelled"), "order_id"]
    assert not dev_dataset.tables["shipments"]["order_id"].isin(cancelled).any()


def test_payment_failures_and_retries(dev_dataset: GeneratedDataset) -> None:
    pay = dev_dataset.tables["payments"]
    o = dev_dataset.tables["orders"]
    failed_orders = pay.loc[pay["payment_status"].eq("failed"), "order_id"]
    assert abs(len(failed_orders) / len(o) - 0.02) < 0.006
    recovered = pay[pay["order_id"].isin(failed_orders) & ~pay["payment_status"].eq("failed")]
    assert len(recovered) > 0  # retries succeed for some
    pf = o.loc[o["cancellation_reason"].eq("payment_failed"), "order_id"]
    assert pf.isin(failed_orders).all()


def test_shipping_delays_and_sla_violations(dev_dataset: GeneratedDataset) -> None:
    sh = dev_dataset.tables["shipments"]
    d = sh[sh["shipment_status"].eq("delivered")]
    promised = pd.to_datetime(d["promised_delivery_date"]).dt.tz_localize("UTC")
    late = d["delivered_ts"].dt.floor("D") > promised
    assert 0.03 < late.mean() < 0.25
    by_carrier = late.groupby(d["carrier"]).mean()
    assert (
        by_carrier["carrier_d"] > by_carrier["carrier_a"]
    )  # carrier_d has the largest extra delay


def test_returns_follow_category_multipliers(dev_dataset: GeneratedDataset) -> None:
    t = dev_dataset.tables
    items = t["order_items"].merge(t["products"][["product_id", "category_id"]], on="product_id")
    items = items.merge(t["categories"][["category_id", "parent_category_id"]], on="category_id")
    top = t["categories"].set_index("category_id")["category_name"]
    items["top"] = items["parent_category_id"].map(top)
    items["returned"] = items["order_item_id"].isin(t["returns"]["order_item_id"])
    rate = items.groupby("top")["returned"].mean()
    assert rate["fashion"] > 2 * rate["grocery"]


# ------------------------------------------------------------------ attribution compatibility
def test_attribution_rules_hold(dev_dataset: GeneratedDataset) -> None:
    t = dev_dataset.tables
    rules = dev_dataset.catalog.conversion_attribution
    a = attr.attribute_orders(t["sessions"], t["orders"], rules)
    conv = attr.session_conversions(t["sessions"], a, rules)
    bots = t["sessions"]["is_bot_traffic"].to_numpy()
    assert not (conv["is_converted"].to_numpy() & bots).any()
    assert set(a["reason"]) <= {
        attr.ATTRIBUTED,
        attr.NO_SESSION,
        attr.OUTSIDE_WINDOW,
        attr.CUSTOMER_MISMATCH,
    }
    assert 0.02 <= (~a["is_attributed"]).mean() <= 0.04
    anon = t["sessions"]["customer_id"].isna().to_numpy()
    assert (conv["is_converted"].to_numpy() & anon).sum() > 0
    assert (conv["attributed_order_count"] > 1).sum() > 0
    rate = attr.conversion_rate(conv)
    assert rate is not None and abs(rate - 0.04) < 0.002


def test_attributed_orders_fall_inside_the_window(dev_dataset: GeneratedDataset) -> None:
    t = dev_dataset.tables
    window = pd.Timedelta(
        minutes=dev_dataset.catalog.conversion_attribution.attribution_window_minutes
    )
    m = (
        t["orders"]
        .dropna(subset=["session_id"])
        .merge(t["sessions"], left_on="session_id", right_on="session_id", suffixes=("", "_s"))
    )
    a = attr.attribute_orders(
        t["sessions"], t["orders"], dev_dataset.catalog.conversion_attribution
    )
    ok = m[m["order_id"].isin(a.loc[a["is_attributed"], "order_id"])]
    end = ok["session_end_ts"].fillna(ok["session_start_ts"])
    assert (ok["order_ts"] >= ok["session_start_ts"]).all()
    assert (ok["order_ts"] <= end + window).all()


# ------------------------------------------------------------------ reviews
def test_review_constraints(dev_dataset: GeneratedDataset) -> None:
    rv = dev_dataset.tables["reviews"]
    assert rv["rating"].between(1, 5).all()
    assert (rv["verified_purchase"] == rv["order_item_id"].notna()).all()
    assert not rv["order_item_id"].dropna().duplicated().any()
    assert rv["verified_purchase"].any() and (~rv["verified_purchase"]).any()
    text = rv["review_text"].dropna()
    assert text.str.len().between(1, 5000).all()
    assert 0.5 < rv["review_text"].notna().mean() < 0.7


def test_ratings_reflect_experience(dev_dataset: GeneratedDataset) -> None:
    t = dev_dataset.tables
    ver = t["reviews"][t["reviews"]["verified_purchase"]].copy()
    ver["returned"] = ver["order_item_id"].isin(t["returns"]["order_item_id"])
    assert (
        ver.loc[ver["returned"], "rating"].mean() < ver.loc[~ver["returned"], "rating"].mean() - 0.3
    )


# ------------------------------------------------------------------ seller quality
def test_seller_quality_distribution(dev_dataset: GeneratedDataset) -> None:
    latent = dev_dataset.truth["seller_latent"]["latent_quality"]
    beta = dev_dataset.config.assumptions.sellers.quality_beta
    assert abs(latent.mean() - beta.mean) < 0.03
    assert latent.between(0, 1).all()
    tiers = dev_dataset.tables["sellers"]["seller_tier"].value_counts(normalize=True)
    for tier, share in dev_dataset.config.assumptions.sellers.tiers.items():
        assert abs(tiers[tier] - share) < 0.02


def test_low_quality_sellers_handle_slower_and_get_more_fault_returns(
    dev_dataset: GeneratedDataset,
) -> None:
    t = dev_dataset.tables
    q = dev_dataset.truth["seller_latent"].set_index("seller_id")["latent_quality"]
    sh = (
        t["shipments"]
        .merge(t["orders"][["order_id", "order_ts"]], on="order_id")
        .dropna(subset=["shipped_ts"])
    )
    sh["handling_h"] = (sh["shipped_ts"] - sh["order_ts"]).dt.total_seconds() / 3600
    sh["q"] = sh["seller_id"].map(q)
    low, high = sh["q"] < sh["q"].quantile(0.2), sh["q"] > sh["q"].quantile(0.8)
    assert sh.loc[low, "handling_h"].median() > sh.loc[high, "handling_h"].median()
    items = t["order_items"].assign(q=lambda d: d["seller_id"].map(q))
    fault = t["returns"][
        t["returns"]["return_reason"].isin(["damaged", "not_as_described", "wrong_item"])
    ]
    items["fault"] = items["order_item_id"].isin(fault["order_item_id"])
    assert items.loc[items["q"] < 0.7, "fault"].mean() > items.loc[items["q"] > 0.9, "fault"].mean()


def test_session_mix(dev_dataset: GeneratedDataset) -> None:
    s = dev_dataset.tables["sessions"]
    cfg = dev_dataset.config.assumptions.sessions
    assert abs(s["is_bot_traffic"].mean() - cfg.bot_session_share) < 0.005
    assert abs(s["customer_id"].isna().mean() - cfg.anonymous_session_share) < 0.02
    assert s.loc[s["is_bot_traffic"], "customer_id"].isna().all()
    assert abs(s["is_bounce"].mean() - cfg.bounce_rate_base) < 0.02


def test_same_seller_basket_share(dev_dataset: GeneratedDataset) -> None:
    """Extra items come from the first item's seller close to the configured share. The small
    shortfall comes from sellers that list a single product and can't supply a second one."""
    items = dev_dataset.tables["order_items"]
    first = items.groupby("order_id")["seller_id"].transform("first")
    extra = items.groupby("order_id").cumcount() > 0
    realized = (items.loc[extra, "seller_id"] == first[extra]).mean()
    target = dev_dataset.config.assumptions.orders.same_seller_item_share
    assert target - 0.08 <= realized <= target + 0.02
