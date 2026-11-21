"""Reference implementation of the session -> order conversion attribution rules.

The rules are defined in ``config/kpi_definitions.yaml#conversion_attribution``. This
pandas version is the executable spec. Unit tests pin its behavior, and the Phase 4
SQL (``mart.fct_sessions``) is reconciled against it on generated data.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from mgip.analytics.kpi_catalog import AttributionRules
from mgip.exceptions import DataValidationError

SESSION_COLUMNS = frozenset(
    {"session_id", "customer_id", "session_start_ts", "session_end_ts", "is_bot_traffic"}
)
ORDER_COLUMNS = frozenset({"order_id", "customer_id", "session_id", "order_ts"})

# Attribution reasons, checked in this order (the first failing rule wins).
NO_SESSION = "no_session"
UNKNOWN_SESSION = "unknown_session"
INELIGIBLE_SESSION = "ineligible_session"
OUTSIDE_WINDOW = "outside_window"
CUSTOMER_MISMATCH = "customer_mismatch"
ATTRIBUTED = "attributed"


def _require_columns(df: pd.DataFrame, required: frozenset[str], name: str) -> None:
    missing = required - set(df.columns)
    if missing:
        raise DataValidationError(f"{name} is missing columns: {sorted(missing)}")


def eligible_sessions_mask(sessions: pd.DataFrame, rules: AttributionRules) -> pd.Series:
    """True for sessions that count in the conversion denominator."""
    _require_columns(sessions, SESSION_COLUMNS, "sessions")
    start = sessions["session_start_ts"]
    end = sessions["session_end_ts"]
    mask = start.notna() & (end.isna() | (end >= start))
    if rules.exclude_bot_sessions:
        mask &= ~sessions["is_bot_traffic"].fillna(False).astype(bool)
    return mask.astype(bool)


def _as_nullable_int(series: pd.Series, name: str) -> pd.Series:
    """IDs are integers by design. Normalize them so all-NULL batches still join correctly."""
    try:
        return series.astype("Int64")
    except (TypeError, ValueError) as exc:
        raise DataValidationError(f"{name} must contain integer IDs") from exc


def attribute_orders(
    sessions: pd.DataFrame, orders: pd.DataFrame, rules: AttributionRules
) -> pd.DataFrame:
    """One row per order: order_id, session_id, customer_id, order_ts, is_attributed, reason."""
    _require_columns(sessions, SESSION_COLUMNS, "sessions")
    _require_columns(orders, ORDER_COLUMNS, "orders")
    if sessions["session_id"].isna().any() or sessions["session_id"].duplicated().any():
        raise DataValidationError("sessions.session_id must be unique and non-null")

    sess = pd.DataFrame(
        {
            "session_id": _as_nullable_int(sessions["session_id"], "sessions.session_id"),
            "session_customer_id": _as_nullable_int(
                sessions["customer_id"], "sessions.customer_id"
            ),
            "session_start_ts": sessions["session_start_ts"],
            "session_end_ts": sessions["session_end_ts"],
            "_eligible": eligible_sessions_mask(sessions, rules),
        }
    )
    ords = pd.DataFrame(
        {
            "order_id": orders["order_id"],
            "customer_id": _as_nullable_int(orders["customer_id"], "orders.customer_id"),
            "session_id": _as_nullable_int(orders["session_id"], "orders.session_id"),
            "order_ts": orders["order_ts"],
        }
    )

    has_session = ords["session_id"].notna()
    merged = ords.merge(sess, on="session_id", how="left", indicator=True, validate="many_to_one")

    window = pd.Timedelta(minutes=rules.attribution_window_minutes)
    window_end = merged["session_end_ts"].fillna(merged["session_start_ts"]) + window
    in_window = (merged["order_ts"] >= merged["session_start_ts"]) & (
        merged["order_ts"] <= window_end
    )
    customer_match = merged["session_customer_id"].isna() | (
        merged["session_customer_id"] == merged["customer_id"]
    )

    conditions = [
        ~has_session.to_numpy(),
        (merged["_merge"] == "left_only").to_numpy(),
        ~merged["_eligible"].fillna(False).astype(bool).to_numpy(),
        ~in_window.fillna(False).astype(bool).to_numpy(),
        (~customer_match.fillna(False).astype(bool).to_numpy())
        if rules.require_customer_match
        else np.zeros(len(merged), dtype=bool),
    ]
    choices = [NO_SESSION, UNKNOWN_SESSION, INELIGIBLE_SESSION, OUTSIDE_WINDOW, CUSTOMER_MISMATCH]
    reason = np.select(conditions, choices, default=ATTRIBUTED)

    return pd.DataFrame(
        {
            "order_id": merged["order_id"].to_numpy(),
            "session_id": merged["session_id"].to_numpy(),
            "customer_id": merged["customer_id"].to_numpy(),
            "order_ts": merged["order_ts"].to_numpy(),
            "is_attributed": reason == ATTRIBUTED,
            "reason": reason,
        }
    )


def session_conversions(
    sessions: pd.DataFrame, attributed_orders: pd.DataFrame, rules: AttributionRules
) -> pd.DataFrame:
    """One row per session with eligibility, conversion flag, order count and resolved customer."""
    eligible = eligible_sessions_mask(sessions, rules)
    hits = attributed_orders[attributed_orders["is_attributed"]].sort_values("order_ts")
    counts = hits.groupby("session_id").size()
    first_customer = hits.groupby("session_id")["customer_id"].first()

    out = pd.DataFrame(
        {
            "session_id": sessions["session_id"].to_numpy(),
            "session_start_ts": sessions["session_start_ts"].to_numpy(),
            "is_eligible": eligible.to_numpy(),
        }
    )
    out["attributed_order_count"] = (
        out["session_id"].map(counts).fillna(0).astype("int64").to_numpy()
    )
    out["is_converted"] = out["is_eligible"] & (out["attributed_order_count"] > 0)
    # Anonymous sessions take their identity from the first attributed order (login at checkout)
    session_customer = pd.Series(sessions["customer_id"].to_numpy(), index=out.index)
    out["resolved_customer_id"] = session_customer.fillna(out["session_id"].map(first_customer))
    return out


def _safe_ratio(numerator: int, denominator: int) -> float | None:
    return None if denominator == 0 else numerator / denominator


def conversion_rate(conversions: pd.DataFrame) -> float | None:
    """Converted eligible sessions / eligible sessions. None if there are no eligible sessions."""
    eligible = conversions["is_eligible"]
    return _safe_ratio(int(conversions.loc[eligible, "is_converted"].sum()), int(eligible.sum()))


def cart_abandonment_rate(sessions: pd.DataFrame, conversions: pd.DataFrame) -> float | None:
    """Eligible cart sessions without an order / eligible cart sessions."""
    if "added_to_cart" not in sessions.columns:
        raise DataValidationError("sessions is missing column: added_to_cart")
    cart = conversions["is_eligible"].to_numpy() & sessions["added_to_cart"].astype(bool).to_numpy()
    abandoned = cart & ~conversions["is_converted"].to_numpy()
    return _safe_ratio(int(abandoned.sum()), int(cart.sum()))


def conversion_rate_by_day(conversions: pd.DataFrame) -> pd.DataFrame:
    """Daily conversion rate bucketed by session start (UTC), per the period_assignment rule."""
    eligible = conversions[conversions["is_eligible"]]
    day = pd.to_datetime(eligible["session_start_ts"], utc=True).dt.floor("D")
    grouped = eligible.groupby(day).agg(
        eligible_sessions=("is_eligible", "size"), converted_sessions=("is_converted", "sum")
    )
    grouped["conversion_rate"] = grouped["converted_sessions"] / grouped["eligible_sessions"]
    grouped.index.name = "session_date"
    return grouped.reset_index()
