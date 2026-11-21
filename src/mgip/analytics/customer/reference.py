"""Independent pandas reference for the Phase 5A customer analytics mart.

Built only from ``core`` tables, the attribution reference (occasion grouping evidence), the KPI
reference (approved NMV / net revenue per line) and config/customer_analytics.yaml. It never reads
mart customer tables, so parity with the SQL is a real cross-check. Money is integer cents. Net
revenue is in 1e-6 dollars.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from sqlalchemy import Engine

from mgip.analytics import attribution as attr
from mgip.analytics import kpi_reference as kref
from mgip.analytics.customer.config import CustomerAnalyticsConfig, monetary_scores

DAY = pd.Timedelta(days=1)


@dataclass
class Inputs:
    orders: pd.DataFrame  # one row per order: ids, timestamps, status, merch/nmv/netrev, basket
    lines: pd.DataFrame  # order_id, line_c, top_cat, cancelled
    sessions: pd.DataFrame
    bridge: pd.DataFrame  # order_id, customer_id, occasion_id
    snapshot_ts: pd.Timestamp
    window_start: pd.Timestamp


def load_inputs(engine: Engine, params: kref.RefParams) -> Inputs:
    core = kref.load_core(engine)
    li = kref.line_facts(core, params)
    with engine.connect() as conn:
        cats = pd.read_sql("SELECT category_id, parent_category_id FROM core.categories", conn)
        prods = pd.read_sql("SELECT product_id, category_id FROM core.products", conn)
    parent = cats.set_index("category_id")["parent_category_id"]
    prods["top_cat"] = prods["category_id"].map(
        lambda c: int(parent[c]) if pd.notna(parent[c]) else int(c)
    )
    li = li.merge(prods[["product_id", "top_cat"]], on="product_id")
    per_order = li.groupby("order_id").agg(
        merch_c=("line_c", "sum"),
        nmv_c=("nmv_c", "sum"),
        netrev_u=("netrev_u", "sum"),
        items=("quantity", "sum"),
        lines=("order_item_id", "size"),
        sellers=("seller_id", "nunique"),
    )
    o = core["orders"].merge(per_order, left_on="order_id", right_index=True)
    o["cancelled"] = o["order_status"] == "cancelled"
    rules = params.catalog.conversion_attribution
    a = attr.attribute_orders(core["sessions"], core["orders"], rules)
    o = o.merge(a[["order_id", "is_attributed"]], on="order_id")
    key = np.where(o["is_attributed"], o["session_id"].astype("float"), np.nan)
    o["group_session"] = key
    grouped = (
        o[o["is_attributed"]].groupby(["customer_id", "session_id"])["order_id"].transform("min")
    )
    o["occasion_id"] = o["order_id"]
    o.loc[o["is_attributed"], "occasion_id"] = grouped
    lines = li[["order_id", "line_c", "top_cat", "cancelled", "customer_id"]]
    conv = attr.session_conversions(core["sessions"], a, rules)
    sessions = core["sessions"][["session_id", "customer_id"]].copy()
    sessions["is_eligible"] = conv["is_eligible"].to_numpy()
    sessions["is_converted"] = conv["is_converted"].to_numpy()
    return Inputs(
        o,
        lines,
        sessions,
        o[["order_id", "customer_id", "occasion_id"]],
        params.snapshot_ts,
        params.window_start,
    )


def asof_dates(inp: Inputs) -> list[pd.Timestamp]:
    start = (inp.window_start.to_period("M") + 1).to_timestamp().tz_localize("UTC")
    return list(pd.date_range(start, inp.snapshot_ts.normalize(), freq="MS"))


US_PER_DAY = 86_400_000_000


def _whole_days(delta: pd.Series) -> pd.Series:
    """floor(delta / 1 day) using exact integer microseconds (NaT -> very negative, never > H)."""
    us = delta.to_numpy(dtype="timedelta64[us]").astype(np.int64)
    return pd.Series(us // US_PER_DAY, index=delta.index)


def compute_asof(inp: Inputs, cfg: CustomerAnalyticsConfig) -> pd.DataFrame:
    o, li = inp.orders, inp.lines
    frames = []
    for t in asof_dates(inp):
        counted = o[(o["order_ts"] < t) & (o["cancelled_ts"].isna() | (o["cancelled_ts"] >= t))]
        if counted.empty:
            continue
        occ = counted.groupby(["customer_id", "occasion_id"]).agg(
            ts=("order_ts", "min"), n=("order_id", "size")
        )
        c = occ.groupby("customer_id").agg(
            first_ts=("ts", "min"),
            last_ts=("ts", "max"),
            frequency=("ts", "size"),
            orders=("n", "sum"),
        )
        c["value_c"] = counted.groupby("customer_id")["merch_c"].sum()
        cat = (
            li[li["order_id"].isin(counted["order_id"])]
            .groupby(["customer_id", "top_cat"])["line_c"]
            .sum()
        )
        cat_df = cat.reset_index().sort_values(
            ["customer_id", "line_c", "top_cat"], ascending=[True, False, True]
        )
        top = cat_df.groupby("customer_id").first()
        c["primary_category_id"] = top["top_cat"]
        c["top_v"] = top["line_c"]
        c["category_count"] = cat_df.groupby("customer_id").size()
        c["tenure_days"] = _whole_days(t - c["first_ts"])
        c["recency_days"] = _whole_days(t - c["last_ts"])
        c["r_score"] = [cfg.recency_score(int(x)) for x in c["recency_days"]]
        c["f_score"] = [cfg.frequency_score(int(x)) for x in c["frequency"]]
        c["m_score"] = monetary_scores(
            np.array(c["value_c"].tolist(), dtype=object), cfg.rfm.monetary_quantiles
        )
        c["segment"] = [
            cfg.segment(int(r), int(tn), int(rs), int(fs), int(ms))
            for r, tn, rs, fs, ms in zip(
                c["recency_days"],
                c["tenure_days"],
                c["r_score"],
                c["f_score"],
                c["m_score"],
                strict=True,
            )
        ]
        c["churn_state"] = [
            cfg.churn_state(int(r), int(tn))
            for r, tn in zip(c["recency_days"], c["tenure_days"], strict=True)
        ]
        c["asof_date"] = t.date()
        frames.append(c.reset_index())
    return pd.concat(frames, ignore_index=True)


def compute_labels(inp: Inputs, asof: pd.DataFrame, cfg: CustomerAnalyticsConfig) -> pd.DataFrame:
    h = pd.Timedelta(days=cfg.inactivity_horizon_days)
    o = inp.orders[["customer_id", "order_ts", "cancelled_ts"]]
    out = []
    for t_date, grp in asof.groupby("asof_date"):
        t0 = pd.Timestamp(str(t_date), tz="UTC")
        t1 = t0 + h
        win = o[
            (o["order_ts"] >= t0)
            & (o["order_ts"] < t1)
            & (o["cancelled_ts"].isna() | (o["cancelled_ts"] >= t1))
        ]
        nxt = win.groupby("customer_id")["order_ts"].min()
        g = grp[["asof_date", "customer_id", "churn_state"]].merge(
            nxt.rename("next_occasion_ts"), left_on="customer_id", right_index=True, how="left"
        )
        mature = t1 <= inp.snapshot_ts
        has = g["next_occasion_ts"].notna()
        churned = g["churn_state"] == "observed_churned"
        g["is_label_mature"] = mature
        g["churned_within_h"] = np.where(mature & ~churned, ~has, None)
        g["reactivated_within_h"] = np.where(mature & churned, has, None)
        out.append(g)
    return pd.concat(out, ignore_index=True)


def data_end_occasions(inp: Inputs) -> pd.DataFrame:
    o = inp.orders[~inp.orders["cancelled"]]
    occ = (
        o.groupby(["customer_id", "occasion_id"])
        .agg(
            occasion_ts=("order_ts", "min"),
            order_count=("order_id", "size"),
            merch_c=("merch_c", "sum"),
            nmv_c=("nmv_c", "sum"),
            netrev_u=("netrev_u", "sum"),
        )
        .reset_index()
        .sort_values(["customer_id", "occasion_ts", "occasion_id"])
    )
    occ["occasion_seq"] = occ.groupby("customer_id").cumcount() + 1
    occ["next_ts"] = occ.groupby("customer_id")["occasion_ts"].shift(-1)
    occ["prev_ts"] = occ.groupby("customer_id")["occasion_ts"].shift(1)
    occ["month"] = occ["occasion_ts"].dt.tz_convert("UTC").dt.tz_localize(None).dt.to_period("M")
    return occ


def compute_activity(inp: Inputs, cfg: CustomerAnalyticsConfig) -> pd.DataFrame:
    occ = data_end_occasions(inp)
    h = cfg.inactivity_horizon_days
    first_month = occ.groupby("customer_id")["month"].transform("min")
    occ["is_new"] = occ["month"] == first_month
    gap_days = _whole_days(occ["occasion_ts"] - occ["prev_ts"])
    occ["react"] = occ["prev_ts"].notna() & (gap_days > h)
    churn_ts = occ["occasion_ts"] + pd.Timedelta(days=h + 1)
    churn_mask = (occ["next_ts"].isna() | (occ["next_ts"] >= churn_ts)) & (
        churn_ts < inp.snapshot_ts
    )
    churn_month = churn_ts[churn_mask].dt.tz_convert("UTC").dt.tz_localize(None).dt.to_period("M")
    churned = (
        pd.DataFrame({"m": churn_month, "c": occ.loc[churn_mask, "customer_id"]})
        .groupby("m")["c"]
        .nunique()
    )
    months = pd.period_range(
        inp.window_start.to_period("M"), (inp.snapshot_ts.tz_localize(None) - DAY).to_period("M")
    )
    rows = []
    for m in months:
        x = occ[occ["month"] == m]
        rows.append(
            {
                "month_start": m.to_timestamp().date(),
                "active_customers": x["customer_id"].nunique(),
                "new_customers": x.loc[x["is_new"], "customer_id"].nunique(),
                "reactivated_customers": x.loc[x["react"], "customer_id"].nunique(),
                "newly_churned_customers": int(churned.get(m, 0)),
                "occasions": len(x),
                "orders": int(x["order_count"].sum()),
                "nmv_new_c": int(x.loc[x["is_new"], "nmv_c"].sum()),
                "nmv_returning_c": int(x.loc[~x["is_new"], "nmv_c"].sum()),
            }
        )
    return pd.DataFrame(rows)


def compute_profile(inp: Inputs, asof: pd.DataFrame, cfg: CustomerAnalyticsConfig) -> pd.DataFrame:
    occ = data_end_occasions(inp)
    o = inp.orders[~inp.orders["cancelled"]]
    p = occ.groupby("customer_id").agg(
        occasions=("occasion_id", "size"),
        orders=("order_count", "sum"),
        first_ts=("occasion_ts", "min"),
        last_ts=("occasion_ts", "max"),
        merch_c=("merch_c", "sum"),
        nmv_c=("nmv_c", "sum"),
        netrev_u=("netrev_u", "sum"),
    )
    p["first_nmv_c"] = occ[occ["occasion_seq"] == 1].set_index("customer_id")["nmv_c"]
    p["tenure_days"] = _whole_days(inp.snapshot_ts - p["first_ts"])
    p["recency_days"] = _whole_days(inp.snapshot_ts - p["last_ts"])
    p["items_sum"] = o.groupby("customer_id")["items"].sum()
    p["lines_sum"] = o.groupby("customer_id")["lines"].sum()
    p["sellers_sum"] = o.groupby("customer_id")["sellers"].sum()
    gaps = (occ["next_ts"] - occ["occasion_ts"]).dt.total_seconds() / 86400
    p["median_gap_days"] = (
        pd.DataFrame({"c": occ["customer_id"], "g": gaps}).dropna().groupby("c")["g"].median()
    )
    li = inp.lines[~inp.lines["cancelled"]]
    cat = li.groupby(["customer_id", "top_cat"])["line_c"].sum().reset_index()
    cat = cat.sort_values(["customer_id", "line_c", "top_cat"], ascending=[True, False, True])
    p["primary_category_id"] = cat.groupby("customer_id")["top_cat"].first()
    p["category_count"] = cat.groupby("customer_id").size()
    ses = inp.sessions[inp.sessions["customer_id"].notna()]
    cur = asof[asof["asof_date"] == inp.snapshot_ts.normalize().date()].set_index("customer_id")
    p["segment_at_snapshot"] = cur["segment"]
    p["churn_state_at_snapshot"] = cur["churn_state"]
    p["registered_sessions"] = ses[ses["is_eligible"]].groupby("customer_id").size()
    p["registered_converted_sessions"] = ses[ses["is_converted"]].groupby("customer_id").size()
    p[["registered_sessions", "registered_converted_sessions"]] = (
        p[["registered_sessions", "registered_converted_sessions"]].fillna(0).astype(np.int64)
    )
    return p.reset_index()


def compute_all(
    engine: Engine, params: kref.RefParams, cfg: CustomerAnalyticsConfig
) -> dict[str, Any]:
    inp = load_inputs(engine, params)
    asof = compute_asof(inp, cfg)
    return {
        "inputs": inp,
        "asof": asof,
        "labels": compute_labels(inp, asof, cfg),
        "occasions": data_end_occasions(inp),
        "activity": compute_activity(inp, cfg),
        "profile": compute_profile(inp, asof, cfg),
    }
