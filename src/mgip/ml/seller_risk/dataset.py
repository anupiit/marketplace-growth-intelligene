"""Feature dictionary, example loading and the chronological, purged split."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from datetime import date
from itertools import pairwise

import pandas as pd
from sqlalchemy import Engine, text

from mgip.exceptions import PipelineError
from mgip.ml.seller_risk.config import SellerRiskMlConfig, add_months


@dataclass(frozen=True)
class Feature:
    name: str
    family: str
    unit: str
    definition: str
    missing: str = "never NULL"
    log_scale: bool = False


W = "W = lines ordered in [T - 90 d, T); events count only if timestamped before T"
FEATURES: tuple[Feature, ...] = (
    Feature("lines_90d", "volume", "lines", f"order lines in W. {W}", log_scale=True),
    Feature("orders_90d", "volume", "orders", "distinct orders in W", log_scale=True),
    Feature("units_90d", "volume", "units", "sum of quantity in W", log_scale=True),
    Feature("gmv_90d", "value", "currency", "list price x quantity in W", log_scale=True),
    Feature(
        "merchandise_90d",
        "value",
        "currency",
        "line totals after discounts, before refunds",
        log_scale=True,
    ),
    Feature(
        "avg_line_value",
        "value",
        "currency",
        "merchandise_90d / lines_90d",
        "NULL if no lines",
        True,
    ),
    Feature(
        "volume_trend",
        "trend",
        "ratio",
        "(lines in last 30 d - lines in first 30 d of W) / lines_90d",
        "NULL if no lines",
    ),
    Feature(
        "multi_seller_line_share",
        "composition",
        "ratio",
        "share of W lines on multi-seller orders",
        "NULL if no lines",
    ),
    Feature(
        "cancelled_line_rate",
        "cancellation",
        "ratio",
        "W lines whose order was cancelled before T",
        "NULL if no lines",
    ),
    Feature(
        "fault_cancel_rate",
        "cancellation",
        "ratio",
        "attributed seller-fault (single-seller OOS) cancellation before T",
        "NULL if no lines",
    ),
    Feature(
        "handling_due_lines",
        "handling",
        "lines",
        "W lines whose handling deadline passed before T",
        log_scale=True,
    ),
    Feature(
        "late_handling_rate",
        "handling",
        "ratio",
        "approved late rule (COD/prepaid clock) / handling_due_lines",
        "NULL if none due",
    ),
    Feature(
        "open_overdue_share",
        "handling",
        "ratio",
        "deadline passed, unshipped and order open at T / handling_due_lines",
        "NULL if none due",
    ),
    Feature(
        "avg_handling_hours",
        "handling",
        "hours",
        "mean shipped_ts - handling start, lines shipped before T",
        "NULL if none shipped",
    ),
    Feature("delivered_lines", "returns", "lines", "W lines delivered before T", log_scale=True),
    Feature(
        "fault_return_rate",
        "returns",
        "ratio",
        "seller-fault requests before T not rejected before T / delivered_lines",
        "NULL if none delivered",
    ),
    Feature(
        "return_request_rate",
        "returns",
        "ratio",
        "any-reason requests before T not rejected before T / delivered_lines",
        "NULL if none delivered",
    ),
    Feature(
        "return_rejected_share",
        "returns",
        "ratio",
        "requests rejected before T / requested before T (dated lifecycle rows)",
        "NULL if no request",
    ),
    Feature(
        "verified_reviews",
        "reviews",
        "reviews",
        "verified reviews on W lines posted before T",
        log_scale=True,
    ),
    Feature(
        "review_rate",
        "reviews",
        "ratio",
        "verified_reviews / delivered_lines",
        "NULL if none delivered",
    ),
    Feature("avg_rating", "reviews", "stars", "mean rating of those reviews", "NULL if no review"),
    Feature(
        "negative_review_share",
        "reviews",
        "ratio",
        "share of those reviews with rating <= 2",
        "NULL if no review",
    ),
    Feature(
        "due_shipments",
        "delivery",
        "shipments",
        "W shipments delivered before T or promised before T",
        log_scale=True,
    ),
    Feature(
        "on_time_rate",
        "delivery",
        "ratio",
        "delivered before T on/before promised date / due_shipments",
        "NULL if none due",
    ),
    Feature(
        "avg_delivery_days",
        "delivery",
        "days",
        "mean delivered_ts - order_ts, delivered before T",
        "NULL if none delivered",
    ),
    Feature(
        "top_category_share",
        "composition",
        "ratio",
        "share of W lines in the main top-level category",
        "NULL if no lines",
    ),
    Feature("category_count", "composition", "categories", "distinct top-level categories in W"),
    Feature("tenure_days", "seller", "days", "floor((T - onboarded_ts) / 1 day)"),
    Feature(
        "policy_lines",
        "policy",
        "lines",
        "approved rule window lines at T ([T-120 d, T-30 d))",
        log_scale=True,
    ),
    Feature(
        "policy_defect_rate",
        "policy",
        "ratio",
        "approved point-in-time seller_defect_rate at T",
        "NULL below 20 lines",
    ),
    Feature(
        "policy_cancellation_rate",
        "policy",
        "ratio",
        "approved seller_cancellation_rate at T",
        "NULL below 20 lines",
    ),
    Feature(
        "policy_late_handling_rate",
        "policy",
        "ratio",
        "approved late_handling_rate at T",
        "NULL below 20 lines",
    ),
    Feature(
        "policy_fault_return_rate",
        "policy",
        "ratio",
        "approved seller_fault_return_rate at T",
        "NULL below 20 lines",
    ),
    Feature(
        "policy_avg_rating",
        "policy",
        "stars",
        "approved avg_verified_rating at T",
        "NULL below 20 lines or no review",
    ),
    Feature(
        "policy_verified_reviews",
        "policy",
        "reviews",
        "approved verified_reviews at T",
        log_scale=True,
    ),
)
CATEGORICAL: tuple[Feature, ...] = (
    Feature(
        "main_top_category",
        "composition",
        "category",
        "top-level category with most W lines (tie: lowest id)",
        "NULL if no lines -> 'none'",
    ),
)
NUMERIC = tuple(f.name for f in FEATURES)
CATEGORICAL_NAMES = tuple(f.name for f in CATEGORICAL)
LOG_SCALE = tuple(f.name for f in FEATURES if f.log_scale)
INPUT_COLUMNS = NUMERIC + CATEGORICAL_NAMES
# Stored for transparency, not model inputs: the two components of volume_trend.
AUXILIARY = ("lines_recent", "lines_early")
# Never model inputs: identifiers, dates, the rule tier and forward outcome columns.
EXCLUDED = (
    "seller_id",
    "snapshot_date",
    "feature_window_start",
    "state_at_t",
    "outcome",
    "label",
    "future_high",
    "future_classified",
    "first_high_snapshot",
    "horizon_end",
    "is_mature",
)
SPLITS = ("train", "validation", "test")


def load_examples(engine: Engine) -> pd.DataFrame:
    """Every seller x snapshot row: features + label metadata (labels stay in their own columns)."""
    with engine.connect() as conn:
        df = pd.read_sql(
            text(
                "SELECT f.*, l.state_at_t, l.outcome, l.in_population, l.label, l.horizon_end "
                "FROM mart.ml_seller_features f JOIN mart.ml_seller_risk_labels l "
                "USING (seller_id, snapshot_date) ORDER BY f.snapshot_date, f.seller_id"
            ),
            conn,
            coerce_float=True,
        )
    df["snapshot_date"] = pd.to_datetime(df["snapshot_date"])
    df[list(NUMERIC)] = df[list(NUMERIC)].astype(float)
    return df


def assign_split(df: pd.DataFrame, cfg: SellerRiskMlConfig) -> pd.Series:
    """'train' | 'validation' | 'test' | 'gap' | 'unlabeled_period' by snapshot date only."""
    out = pd.Series("gap", index=df.index, dtype=object)
    d = df["snapshot_date"].dt.date
    for name in SPLITS:
        period = getattr(cfg.split, name)
        out[(d >= period.first) & (d <= period.last)] = name
    out[d > cfg.split.test.last] = "unlabeled_period"
    return out


@dataclass(frozen=True)
class SupervisedData:
    frames: dict[str, pd.DataFrame]  # split -> eligible labeled examples

    def X(self, split: str) -> pd.DataFrame:  # noqa: N802
        return self.frames[split][list(INPUT_COLUMNS)]

    def y(self, split: str) -> pd.Series:
        return self.frames[split]["label"].astype(int)


def supervised(df: pd.DataFrame, cfg: SellerRiskMlConfig) -> SupervisedData:
    split = assign_split(df, cfg)
    eligible = df["in_population"].astype(bool) & df["label"].notna()
    frames = {s: df[eligible & (split == s)].reset_index(drop=True) for s in SPLITS}
    check_split(frames, cfg)
    return SupervisedData(frames)


def check_split(frames: dict[str, pd.DataFrame], cfg: SellerRiskMlConfig) -> None:
    """Chronology and purge: a split's last label horizon ends no later than the next split."""
    h = cfg.target.horizon_snapshots
    for name in SPLITS:
        if frames[name].empty:
            raise PipelineError(f"split '{name}' has no eligible labeled examples")
    for a, b in pairwise(SPLITS):
        last_t = frames[a]["snapshot_date"].max().date()
        first_t = frames[b]["snapshot_date"].min().date()
        if add_months(last_t, h) > first_t:
            raise PipelineError(f"{a} label horizon ({last_t} + {h} m) overlaps {b} ({first_t})")
        if frames[a]["horizon_end"].max() > frames[b]["snapshot_date"].min().date():
            raise PipelineError(f"{a} labels observe beyond the start of {b}")
    keys = [set(zip(f["seller_id"], f["snapshot_date"], strict=True)) for f in frames.values()]
    if keys[0] & keys[1] or keys[0] & keys[2] or keys[1] & keys[2]:
        raise PipelineError("a seller-snapshot example appears in more than one split")


def frame_md5(df: pd.DataFrame) -> str:
    return hashlib.md5(  # noqa: S324  (content fingerprint, not security)
        pd.util.hash_pandas_object(df, index=False).to_numpy().tobytes()
    ).hexdigest()


def period_summary(frames: dict[str, pd.DataFrame]) -> dict[str, dict[str, object]]:
    out: dict[str, dict[str, object]] = {}
    for name, f in frames.items():
        first: date = f["snapshot_date"].min().date()
        last: date = f["snapshot_date"].max().date()
        out[name] = {
            "first_snapshot": str(first),
            "last_snapshot": str(last),
            "snapshots": int(f["snapshot_date"].nunique()),
            "examples": len(f),
            "sellers": int(f["seller_id"].nunique()),
            "positives": int(f["label"].sum()),
            "negatives": int((f["label"] == 0).sum()),
            "positive_rate": round(float(f["label"].mean()), 4),
            "label_horizon_end": str(max(f["horizon_end"])),
        }
    return out
