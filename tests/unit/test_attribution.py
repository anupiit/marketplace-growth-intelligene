"""Pins the conversion attribution rules from kpi_definitions.yaml#conversion_attribution."""

from __future__ import annotations

import pandas as pd
import pytest

from mgip.analytics import attribution as attr
from mgip.analytics.kpi_catalog import AttributionRules, load_kpi_catalog
from mgip.exceptions import DataValidationError

T0 = pd.Timestamp("2024-03-01 10:00", tz="UTC")


def ts(minutes: float) -> pd.Timestamp:
    return T0 + pd.Timedelta(minutes=minutes)


@pytest.fixture(scope="module")
def rules() -> AttributionRules:
    return load_kpi_catalog().conversion_attribution


def sessions_df(rows: list[dict[str, object]]) -> pd.DataFrame:
    base = {
        "customer_id": None,
        "session_end_ts": None,
        "is_bot_traffic": False,
        "added_to_cart": False,
    }
    df = pd.DataFrame([{**base, **r} for r in rows])
    for col in ("session_start_ts", "session_end_ts"):
        df[col] = pd.to_datetime(df[col], utc=True)
    return df


def orders_df(rows: list[dict[str, object]]) -> pd.DataFrame:
    df = pd.DataFrame(rows)
    df["order_ts"] = pd.to_datetime(df["order_ts"], utc=True)
    return df


def reason_of(sessions: pd.DataFrame, orders: pd.DataFrame, rules: AttributionRules) -> str:
    return str(attr.attribute_orders(sessions, orders, rules)["reason"].iloc[0])


def test_rules_loaded_from_catalog(rules: AttributionRules) -> None:
    assert rules.model == "checkout_session"
    assert rules.attribution_window_minutes == 30
    assert rules.exclude_bot_sessions and rules.require_customer_match


def test_order_inside_session_is_attributed(rules: AttributionRules) -> None:
    s = sessions_df(
        [{"session_id": 1, "customer_id": 7, "session_start_ts": ts(0), "session_end_ts": ts(15)}]
    )
    o = orders_df([{"order_id": 100, "customer_id": 7, "session_id": 1, "order_ts": ts(10)}])
    assert reason_of(s, o, rules) == attr.ATTRIBUTED


@pytest.mark.parametrize(
    ("order_minute", "expected"),
    [
        (15 + 30, attr.ATTRIBUTED),  # exactly at window end: inclusive
        (15 + 30.5, attr.OUTSIDE_WINDOW),  # just after window end
        (-1, attr.OUTSIDE_WINDOW),  # before session start
    ],
)
def test_attribution_window_boundaries(
    rules: AttributionRules, order_minute: float, expected: str
) -> None:
    s = sessions_df(
        [{"session_id": 1, "customer_id": 7, "session_start_ts": ts(0), "session_end_ts": ts(15)}]
    )
    o = orders_df(
        [{"order_id": 100, "customer_id": 7, "session_id": 1, "order_ts": ts(order_minute)}]
    )
    assert reason_of(s, o, rules) == expected


def test_missing_session_end_falls_back_to_start(rules: AttributionRules) -> None:
    s = sessions_df([{"session_id": 1, "customer_id": 7, "session_start_ts": ts(0)}])
    inside = orders_df([{"order_id": 1, "customer_id": 7, "session_id": 1, "order_ts": ts(30)}])
    outside = orders_df([{"order_id": 2, "customer_id": 7, "session_id": 1, "order_ts": ts(31)}])
    assert reason_of(s, inside, rules) == attr.ATTRIBUTED
    assert reason_of(s, outside, rules) == attr.OUTSIDE_WINDOW


def test_customer_mismatch_is_not_attributed(rules: AttributionRules) -> None:
    s = sessions_df(
        [{"session_id": 1, "customer_id": 7, "session_start_ts": ts(0), "session_end_ts": ts(15)}]
    )
    o = orders_df([{"order_id": 100, "customer_id": 8, "session_id": 1, "order_ts": ts(10)}])
    assert reason_of(s, o, rules) == attr.CUSTOMER_MISMATCH


def test_anonymous_session_converts_and_resolves_customer(rules: AttributionRules) -> None:
    s = sessions_df(
        [
            {
                "session_id": 1,
                "customer_id": None,
                "session_start_ts": ts(0),
                "session_end_ts": ts(15),
            }
        ]
    )
    o = orders_df([{"order_id": 100, "customer_id": 42, "session_id": 1, "order_ts": ts(10)}])
    attributed = attr.attribute_orders(s, o, rules)
    conv = attr.session_conversions(s, attributed, rules)
    assert bool(conv["is_converted"].iloc[0])
    assert conv["resolved_customer_id"].iloc[0] == 42


def test_bot_session_excluded_from_denominator_and_numerator(rules: AttributionRules) -> None:
    s = sessions_df(
        [
            {"session_id": 1, "customer_id": 7, "session_start_ts": ts(0), "session_end_ts": ts(5)},
            {
                "session_id": 2,
                "session_start_ts": ts(0),
                "session_end_ts": ts(1),
                "is_bot_traffic": True,
            },
        ]
    )
    o = orders_df([{"order_id": 100, "customer_id": 7, "session_id": 2, "order_ts": ts(1)}])
    attributed = attr.attribute_orders(s, o, rules)
    assert attributed["reason"].iloc[0] == attr.INELIGIBLE_SESSION
    conv = attr.session_conversions(s, attributed, rules)
    assert conv["is_eligible"].tolist() == [True, False]
    assert attr.conversion_rate(conv) == 0.0


def test_multiple_orders_one_session_counts_once(rules: AttributionRules) -> None:
    s = sessions_df(
        [
            {
                "session_id": 1,
                "customer_id": 7,
                "session_start_ts": ts(0),
                "session_end_ts": ts(20),
            },
            {"session_id": 2, "customer_id": 9, "session_start_ts": ts(0), "session_end_ts": ts(5)},
        ]
    )
    o = orders_df(
        [
            {"order_id": 100, "customer_id": 7, "session_id": 1, "order_ts": ts(5)},
            {"order_id": 101, "customer_id": 7, "session_id": 1, "order_ts": ts(18)},
        ]
    )
    conv = attr.session_conversions(s, attr.attribute_orders(s, o, rules), rules)
    assert conv.loc[conv["session_id"] == 1, "attributed_order_count"].item() == 2
    assert attr.conversion_rate(conv) == pytest.approx(0.5)  # 1 converted of 2 eligible


def test_unattributed_orders_are_classified(rules: AttributionRules) -> None:
    s = sessions_df([{"session_id": 1, "customer_id": 7, "session_start_ts": ts(0)}])
    o = orders_df(
        [
            {"order_id": 100, "customer_id": 7, "session_id": None, "order_ts": ts(1)},
            {"order_id": 101, "customer_id": 7, "session_id": 999, "order_ts": ts(1)},
        ]
    )
    reasons = attr.attribute_orders(s, o, rules)["reason"].tolist()
    assert reasons == [attr.NO_SESSION, attr.UNKNOWN_SESSION]


def test_invalid_session_timestamps_are_ineligible(rules: AttributionRules) -> None:
    s = sessions_df([{"session_id": 1, "session_start_ts": ts(10), "session_end_ts": ts(0)}])
    assert not attr.eligible_sessions_mask(s, rules).iloc[0]


def test_conversion_rate_none_without_eligible_sessions(rules: AttributionRules) -> None:
    s = sessions_df([{"session_id": 1, "session_start_ts": ts(0), "is_bot_traffic": True}])
    o = orders_df([{"order_id": 1, "customer_id": 1, "session_id": None, "order_ts": ts(0)}])
    conv = attr.session_conversions(s, attr.attribute_orders(s, o, rules), rules)
    assert attr.conversion_rate(conv) is None


def test_cart_abandonment_uses_same_eligibility(rules: AttributionRules) -> None:
    s = sessions_df(
        [
            {"session_id": 1, "customer_id": 7, "session_start_ts": ts(0), "added_to_cart": True},
            {"session_id": 2, "session_start_ts": ts(0), "added_to_cart": True},
            {
                "session_id": 3,
                "session_start_ts": ts(0),
                "added_to_cart": True,
                "is_bot_traffic": True,
            },
            {"session_id": 4, "session_start_ts": ts(0), "added_to_cart": False},
        ]
    )
    o = orders_df([{"order_id": 1, "customer_id": 7, "session_id": 1, "order_ts": ts(1)}])
    conv = attr.session_conversions(s, attr.attribute_orders(s, o, rules), rules)
    assert attr.cart_abandonment_rate(s, conv) == pytest.approx(0.5)  # session 2 of {1, 2}


def test_period_assigned_by_session_start(rules: AttributionRules) -> None:
    start = pd.Timestamp("2024-03-01 23:55", tz="UTC")
    s = sessions_df(
        [
            {
                "session_id": 1,
                "customer_id": 7,
                "session_start_ts": start,
                "session_end_ts": start + pd.Timedelta(minutes=10),
            }
        ]
    )
    o = orders_df(
        [
            {
                "order_id": 1,
                "customer_id": 7,
                "session_id": 1,
                "order_ts": start + pd.Timedelta(minutes=8),
            }
        ]
    )  # next calendar day
    daily = attr.conversion_rate_by_day(
        attr.session_conversions(s, attr.attribute_orders(s, o, rules), rules)
    )
    assert daily["session_date"].dt.date.tolist() == [pd.Timestamp("2024-03-01").date()]
    assert daily["converted_sessions"].tolist() == [1]


def test_cancelled_status_is_irrelevant_to_attribution(rules: AttributionRules) -> None:
    s = sessions_df([{"session_id": 1, "customer_id": 7, "session_start_ts": ts(0)}])
    o = orders_df(
        [
            {
                "order_id": 1,
                "customer_id": 7,
                "session_id": 1,
                "order_ts": ts(1),
                "order_status": "cancelled",
            }
        ]
    )
    assert reason_of(s, o, rules) == attr.ATTRIBUTED


def test_missing_columns_raise(rules: AttributionRules) -> None:
    with pytest.raises(DataValidationError, match="missing columns"):
        attr.attribute_orders(pd.DataFrame({"session_id": [1]}), pd.DataFrame(), rules)


def test_duplicate_session_ids_raise(rules: AttributionRules) -> None:
    s = sessions_df(
        [{"session_id": 1, "session_start_ts": ts(0)}, {"session_id": 1, "session_start_ts": ts(1)}]
    )
    o = orders_df([{"order_id": 1, "customer_id": 1, "session_id": 1, "order_ts": ts(0)}])
    with pytest.raises(DataValidationError, match="unique"):
        attr.attribute_orders(s, o, rules)
