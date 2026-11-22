"""Independent pandas reference for mart.ml_seller_features and mart.ml_seller_risk_labels.

Built from ``core`` only (through the KPI reference's line facts and its independently computed
rule tiers), never from the mart. Same definitions as sql/marts/45 and 46; see the docstrings there.
"""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from typing import Any

import numpy as np
import pandas as pd
from sqlalchemy import Engine

from mgip.analytics import kpi_reference as kref
from mgip.generation.schema import CURRENT_LIFECYCLE_VERSION
from mgip.ml.seller_risk.config import SellerRiskMlConfig

DAY = pd.Timedelta(days=1)
HOUR = pd.Timedelta(hours=1)
CLASSIFIED = ("low", "medium", "high")


@dataclass(frozen=True)
class RefInputs:
    core: dict[str, pd.DataFrame]
    lines: pd.DataFrame
    tiers: pd.DataFrame
    top_category: pd.DataFrame  # product_id -> top_category_id, top_category_name


def load_inputs(engine: Engine, params: kref.RefParams) -> RefInputs:
    core = kref.load_core(engine)
    with engine.connect() as conn:
        cats = pd.read_sql(
            "SELECT category_id, parent_category_id, category_name FROM core.categories", conn
        )
        prods = pd.read_sql("SELECT product_id, category_id FROM core.products", conn)
    top_id = cats["parent_category_id"].fillna(cats["category_id"]).astype(np.int64)
    names = cats.set_index("category_id")["category_name"]
    cats = cats.assign(top_category_id=top_id, top_category_name=top_id.map(names))
    top = prods.merge(
        cats[["category_id", "top_category_id", "top_category_name"]], on="category_id"
    )
    lines = kref.line_facts(core, params)
    tiers = kref.compute_risk_tiers(core, params, lines)
    return RefInputs(
        core, lines, tiers, top[["product_id", "top_category_id", "top_category_name"]]
    )


def _observable_return_lines(
    core: dict[str, pd.DataFrame],
    p: kref.RefParams,
    s: pd.Timestamp,
    reasons: tuple[str, ...] | None,
) -> set[int]:
    """Lines with a request before s that is not rejected before s (legacy rows as in kref)."""
    r = core["returns"]
    r = r[r["requested_ts"] < s]
    if reasons is not None:
        r = r[r["return_reason"].isin(reasons)]
    full = r["lifecycle_version"] == CURRENT_LIFECYCLE_VERSION
    rejected_before = r["rejected_ts"].notna() & (r["rejected_ts"] < s)
    legacy_ok = (s < p.snapshot_date) | (r["return_status"] != "rejected")
    keep = np.where(full, ~rejected_before, legacy_ok)
    return {int(x) for x in r.loc[keep, "order_item_id"]}


def _records(df: pd.DataFrame) -> list[dict[str, Any]]:
    return [{str(k): v for k, v in r.items()} for r in df.to_dict("records")]


def _ratio(num: int, den: int) -> Fraction | None:
    return None if den == 0 else Fraction(num, den)


def compute_features(inp: RefInputs, p: kref.RefParams, cfg: SellerRiskMlConfig) -> pd.DataFrame:
    sd = p.catalog.shared_definitions
    window = pd.Timedelta(days=cfg.features.window_days)
    recent = pd.Timedelta(days=cfg.features.trend_recent_days)
    sla = pd.Timedelta(days=sd.seller_handling_sla_days)
    li = inp.lines.merge(inp.top_category, on="product_id")
    core = inp.core
    sh = core["shipments"].merge(core["orders"][["order_id", "order_ts"]], on="order_id")
    rv = (
        core["reviews"]
        .dropna(subset=["order_item_id"])
        .drop(columns="seller_id")
        .astype({"order_item_id": np.int64})
    )  # the line's seller is authoritative
    onboarded = core["sellers"].set_index("seller_id")["onboarded_ts"]
    tiers = inp.tiers.copy()
    tiers["snapshot_date"] = pd.to_datetime(tiers["snapshot_date"])
    fault = tuple(sd.seller_fault_return_reasons)
    rows: list[dict[str, Any]] = []
    for s_naive in sorted(tiers["snapshot_date"].unique()):
        grid = tiers[tiers["snapshot_date"] == s_naive]
        s = pd.Timestamp(s_naive).tz_localize("UTC")
        w = li[(li["order_ts"] >= s - window) & (li["order_ts"] < s)].copy()
        f_ret = _observable_return_lines(core, p, s, fault)
        any_ret = _observable_return_lines(core, p, s, None)
        cancelled = w["cancelled_ts"].notna() & (w["cancelled_ts"] < s)
        shipped_before = w["shipped_ts"].notna() & (w["shipped_ts"] < s)
        due = w["deadline"].notna() & (w["deadline"] < s)
        w = w.assign(
            recent=w["order_ts"] >= s - recent,
            early=w["order_ts"] < s - window + recent,
            multi=w["order_seller_count"] > 1,
            cancelled=cancelled,
            fault_cancel=w["f_cancel"] & cancelled,
            due=due,
            late=due
            & ~(w["shipped_ts"].notna() & (w["shipped_ts"] <= w["deadline"]))
            & ~(w["cancelled_ts"].notna() & (w["cancelled_ts"] < w["deadline"])),
            overdue=due & ~shipped_before & ~cancelled,
            h_hours=((w["shipped_ts"] - (w["deadline"] - sla)) / HOUR).where(
                shipped_before & w["deadline"].notna()
            ),
            delivered=w["delivered_ts"].notna() & (w["delivered_ts"] < s),
        )
        w["fault_return"] = w["delivered"] & w["order_item_id"].isin(f_ret)
        w["return_request"] = w["delivered"] & w["order_item_id"].isin(any_ret)
        rr = core["returns"]
        rr = rr[
            (rr["lifecycle_version"] == CURRENT_LIFECYCLE_VERSION)
            & (rr["requested_ts"] < s)
            & rr["order_item_id"].isin(w["order_item_id"])
        ].merge(w[["order_item_id", "seller_id"]], on="order_item_id")
        rr["rej"] = rr["rejected_ts"].notna() & (rr["rejected_ts"] < s)
        wr = rv[rv["review_ts"] < s].merge(w[["order_item_id", "seller_id"]], on="order_item_id")
        wr["neg"] = wr["rating"] <= sd.negative_review_max_rating
        ws = sh[(sh["order_ts"] >= s - window) & (sh["order_ts"] < s)].copy()
        dlv = ws["delivered_ts"].notna() & (ws["delivered_ts"] < s)
        ws["due"] = dlv | (ws["promised_delivery_date"] < s.tz_localize(None))
        ws["on_time"] = dlv & (
            ws["delivered_ts"].dt.tz_convert("UTC").dt.tz_localize(None).dt.normalize()
            <= ws["promised_delivery_date"]
        )
        ws["d_days"] = ((ws["delivered_ts"] - ws["order_ts"]).dt.total_seconds() / 86400).where(dlv)
        by_line = dict(tuple(w.groupby("seller_id")))
        by_ret = dict(tuple(rr.groupby("seller_id")))
        by_rev = dict(tuple(wr.groupby("seller_id")))
        by_sh = dict(tuple(ws.groupby("seller_id")))
        for t in _records(grid):
            sid = int(t["seller_id"])
            g = by_line.get(sid, w.iloc[0:0])
            n = len(g)
            cats = g.groupby(["top_category_id", "top_category_name"]).size().reset_index(name="n")
            cats = cats.sort_values(["n", "top_category_id"], ascending=[False, True])
            rj = by_ret.get(sid, rr.iloc[0:0])
            rw = by_rev.get(sid, wr.iloc[0:0])
            sp = by_sh.get(sid, ws.iloc[0:0])
            merch = sum(int(x) for x in g["line_c"])
            n_del, n_due, n_rev = int(g["delivered"].sum()), int(g["due"].sum()), len(rw)
            rows.append(
                {
                    "seller_id": sid,
                    "snapshot_date": s.tz_localize(None),
                    "feature_window_start": (s - window).tz_localize(None),
                    "lines_90d": n,
                    "orders_90d": int(g["order_id"].nunique()),
                    "units_90d": int(g["quantity"].sum()),
                    "gmv_90d": Fraction(sum(int(x) for x in g["gross_c"]), 100),
                    "merchandise_90d": Fraction(merch, 100),
                    "avg_line_value": None if n == 0 else Fraction(merch, 100 * n),
                    "lines_recent": int(g["recent"].sum()),
                    "lines_early": int(g["early"].sum()),
                    "volume_trend": _ratio(int(g["recent"].sum()) - int(g["early"].sum()), n),
                    "multi_seller_line_share": _ratio(int(g["multi"].sum()), n),
                    "cancelled_line_rate": _ratio(int(g["cancelled"].sum()), n),
                    "fault_cancel_rate": _ratio(int(g["fault_cancel"].sum()), n),
                    "handling_due_lines": n_due,
                    "late_handling_rate": _ratio(int(g["late"].sum()), n_due),
                    "open_overdue_share": _ratio(int(g["overdue"].sum()), n_due),
                    "avg_handling_hours": None
                    if g["h_hours"].notna().sum() == 0
                    else float(g["h_hours"].mean()),
                    "delivered_lines": n_del,
                    "fault_return_rate": _ratio(int(g["fault_return"].sum()), n_del),
                    "return_request_rate": _ratio(int(g["return_request"].sum()), n_del),
                    "return_rejected_share": _ratio(int(rj["rej"].sum()), len(rj)),
                    "verified_reviews": n_rev,
                    "review_rate": _ratio(n_rev, n_del),
                    "avg_rating": None if n_rev == 0 else Fraction(int(rw["rating"].sum()), n_rev),
                    "negative_review_share": _ratio(int(rw["neg"].sum()), n_rev),
                    "due_shipments": int(sp["due"].sum()),
                    "on_time_rate": _ratio(int(sp["on_time"].sum()), int(sp["due"].sum())),
                    "avg_delivery_days": None
                    if sp["d_days"].notna().sum() == 0
                    else float(sp["d_days"].mean()),
                    "main_top_category": None if cats.empty else cats.iloc[0]["top_category_name"],
                    "top_category_share": None
                    if cats.empty
                    else Fraction(int(cats.iloc[0]["n"]), n),
                    "category_count": len(cats),
                    "tenure_days": int((s - onboarded[sid]) // DAY),
                    "policy_lines": int(t["lines"]),
                    "policy_defect_rate": t["seller_defect_rate"],
                    "policy_cancellation_rate": t["seller_cancellation_rate"],
                    "policy_late_handling_rate": t["late_handling_rate"],
                    "policy_fault_return_rate": t["seller_fault_return_rate"],
                    "policy_avg_rating": t["avg_verified_rating"],
                    "policy_verified_reviews": int(t["verified_reviews"]),
                }
            )
    return pd.DataFrame(rows)


def compute_labels(inp: RefInputs, p: kref.RefParams, cfg: SellerRiskMlConfig) -> pd.DataFrame:
    h = cfg.target.horizon_snapshots
    tiers = inp.tiers[["seller_id", "snapshot_date", "risk_tier"]].copy()
    tiers["snapshot_date"] = pd.to_datetime(tiers["snapshot_date"])
    tier_at = tiers.set_index(["seller_id", "snapshot_date"])["risk_tier"].to_dict()
    end = p.snapshot_date.tz_localize(None)
    rows = []
    for t in _records(tiers):
        day = pd.Timestamp(t["snapshot_date"])
        horizon_end = day + pd.DateOffset(months=h)
        mature = horizon_end <= end
        fut = [
            tier_at.get((t["seller_id"], day + pd.DateOffset(months=k))) for k in range(1, h + 1)
        ]
        highs = [day + pd.DateOffset(months=k + 1) for k, x in enumerate(fut) if x == "high"]
        n_cls = sum(x in CLASSIFIED for x in fut)
        if not mature:
            outcome = "immature"
        elif highs:
            outcome = "positive"
        elif n_cls == h or (not cfg.target.negatives_require_all_classified and n_cls > 0):
            outcome = "negative"
        else:
            outcome = "insufficient_outcome"
        in_pop = t["risk_tier"] in cfg.target.population_states
        rows.append(
            {
                "seller_id": int(t["seller_id"]),
                "snapshot_date": day,
                "state_at_t": t["risk_tier"],
                "horizon_end": horizon_end,
                "is_mature": mature,
                "future_high": len(highs) if mature else None,
                "future_classified": n_cls if mature else None,
                "first_high_snapshot": min(highs) if mature and highs else None,
                "outcome": outcome,
                "in_population": in_pop,
                "label": (1 if outcome == "positive" else 0)
                if in_pop and outcome in ("positive", "negative")
                else None,
            }
        )
    return pd.DataFrame(rows)
