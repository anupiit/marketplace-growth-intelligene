"""Hand-built micro dataset: every expected KPI value below is computed by hand, not by code.

Scenario (snapshot 2024-05-01, window from 2024-01-01):
  O1  C1 in session 1: 2 lines from 2 sellers (L1 P1 2x10.00 -2.00 discount, L2 P2 20.00), 2 shipments.
      S2 shipped late (handling > 2 days) and was delivered after the promise. L1 partially refunded 9.00
      (damaged). L2 got a 2-star verified review.
  O2  C1 in the same session 1 (multi-order session): L3 5.00, cancelled out_of_stock (seller fault).
  O3  C2 checkout in anonymous session 2, 20 min after its end (inside the 30 min window). On time.
      5-star review.
  O4  C2 without a session (unattributed): L5 20.00, lost in transit (due, undelivered).
  Session 3 is a bot, 4 is an abandoned cart, 5 is a bounce. Plus one unverified review.
Commission: leaf_a 10%, leaf_b 20%.
"""

from __future__ import annotations

import json
from decimal import Decimal
from fractions import Fraction

import pytest
from sqlalchemy import Engine, text

from mgip.generation.schema import TABLE_ORDER
from mgip.pipeline.transform import run_transform
from tests.integration.mart_helpers import kpi_mismatches, sql_summary

pytestmark = pytest.mark.integration

ROWS: dict[str, list[tuple]] = {  # type: ignore[type-arg]
    "categories": [
        (1, "top", None, "0.1000"),
        (2, "leaf_a", 1, "0.1000"),
        (3, "leaf_b", 1, "0.2000"),
    ],
    "customers": [
        (1, "2024-01-01T00:00Z", "US", "west", "Springfield", "email", True),
        (2, "2024-01-01T00:00Z", "US", "south", "Shelbyville", "direct", False),
    ],
    "sellers": [
        (1, "Seller One", "2023-12-01T00:00Z", "US", "west", "gold", 1),
        (2, "Seller Two", "2023-12-01T00:00Z", "US", "south", "bronze", 1),
    ],
    "products": [
        (1, 1, 2, "P1", "B", "10.00", "6.00", 500, "2023-12-15T00:00Z", True),
        (2, 2, 3, "P2", "B", "20.00", "10.00", 500, "2023-12-15T00:00Z", True),
        (3, 1, 2, "P3", "B", "5.00", "2.00", 500, "2023-12-15T00:00Z", True),
    ],
    "sessions": [
        (
            1,
            1,
            "2024-01-10T10:00Z",
            "2024-01-10T10:20Z",
            "email",
            "desktop",
            "home",
            5,
            True,
            False,
            False,
        ),
        (
            2,
            None,
            "2024-01-20T12:00Z",
            "2024-01-20T12:10Z",
            "direct",
            "mobile",
            "product",
            4,
            True,
            False,
            False,
        ),
        (
            3,
            None,
            "2024-01-21T03:00Z",
            "2024-01-21T03:01Z",
            "direct",
            "desktop",
            "home",
            1,
            False,
            True,
            True,
        ),
        (
            4,
            2,
            "2024-02-01T18:00Z",
            "2024-02-01T18:12Z",
            "social",
            "mobile",
            "category",
            3,
            True,
            False,
            False,
        ),
        (
            5,
            1,
            "2024-02-05T20:00Z",
            "2024-02-05T20:01Z",
            "organic_search",
            "tablet",
            "search",
            1,
            False,
            True,
            False,
        ),
    ],
    "orders": [
        (
            1,
            1,
            1,
            "2024-01-10T10:15Z",
            "delivered",
            "USD",
            "40.00",
            "2.00",
            "0",
            "0",
            "38.00",
            None,
            None,
            None,
        ),
        (
            2,
            1,
            1,
            "2024-01-10T10:18Z",
            "cancelled",
            "USD",
            "5.00",
            "0",
            "0",
            "0",
            "5.00",
            None,
            "2024-01-10T12:00Z",
            "out_of_stock",
        ),
        (
            3,
            2,
            2,
            "2024-01-20T12:30Z",
            "delivered",
            "USD",
            "10.00",
            "0",
            "0",
            "0",
            "10.00",
            None,
            None,
            None,
        ),
        (
            4,
            2,
            None,
            "2024-02-25T09:00Z",
            "shipped",
            "USD",
            "20.00",
            "0",
            "0",
            "0",
            "20.00",
            None,
            None,
            None,
        ),
    ],
    "order_items": [
        (1, 1, 1, 1, 2, "10.00", "6.00", "2.00", "18.00"),
        (2, 1, 2, 2, 1, "20.00", "10.00", "0", "20.00"),
        (3, 2, 3, 1, 1, "5.00", "2.00", "0", "5.00"),
        (4, 3, 1, 1, 1, "10.00", "6.00", "0", "10.00"),
        (5, 4, 2, 2, 1, "20.00", "10.00", "0", "20.00"),
    ],
    "payments": [
        (1, 1, "credit_card", "succeeded", "38.00", 1, "2024-01-10T10:15:10Z", "2024-01-10T10:16Z"),
        (2, 2, "credit_card", "refunded", "5.00", 1, "2024-01-10T10:18:10Z", "2024-01-10T10:19Z"),
        (
            3,
            3,
            "digital_wallet",
            "succeeded",
            "10.00",
            1,
            "2024-01-20T12:30:10Z",
            "2024-01-20T12:31Z",
        ),
        (4, 4, "debit_card", "succeeded", "20.00", 1, "2024-02-25T09:00:10Z", "2024-02-25T09:01Z"),
    ],
    "shipments": [
        (
            1,
            1,
            1,
            "carrier_a",
            "standard",
            "2024-01-11T09:00Z",
            "2024-01-15",
            "2024-01-13T10:00Z",
            "delivered",
        ),
        (
            2,
            1,
            2,
            "carrier_b",
            "standard",
            "2024-01-13T12:00Z",
            "2024-01-15",
            "2024-01-16T08:00Z",
            "delivered",
        ),
        (
            3,
            3,
            1,
            "carrier_a",
            "standard",
            "2024-01-21T08:00Z",
            "2024-01-25",
            "2024-01-24T12:30Z",
            "delivered",
        ),
        (4, 4, 2, "carrier_d", "express", "2024-02-26T09:00Z", "2024-02-28", None, "lost"),
    ],
    "returns": [  # full lifecycle (core-2.1.0): approved 01-21, received 01-25, refunded 01-26
        (
            1,
            1,
            "2024-01-20T09:00Z",
            "damaged",
            "refunded",
            "9.00",
            "2024-01-25T09:00Z",
            "2024-01-21T09:00Z",
            None,
            "2024-01-26T09:00Z",
            2,
        )
    ],
    "reviews": [
        (1, 2, 1, 2, 2, 2, "Arrived late.", "2024-01-20T10:00Z", True),
        (2, 4, 2, 1, 1, 5, None, "2024-01-26T10:00Z", True),
        (3, None, 1, 1, 3, 4, "Nice", "2024-02-10T10:00Z", False),
    ],
}

EXPECTED = {
    "gmv": Decimal("75.00"),  # 20 + 20 + 5 + 10 + 20
    "nmv": Decimal("59.00"),  # (18 + 20 + 10 + 20) - 9 refund
    "net_revenue": Decimal("9.900000"),  # 9*0.1 + 20*0.2 + 10*0.1 + 20*0.2
    "take_rate": Fraction(99, 590),  # 9.9 / 59
    "order_count": 4,
    "aov": Fraction(68, 3),  # (38 + 10 + 20) / 3 non-cancelled orders
    "session_conversion_rate": Fraction(1, 2),  # sessions 1, 2 of eligible {1, 2, 4, 5}
    "cart_abandonment_rate": Fraction(1, 3),  # session 4 of eligible cart sessions {1, 2, 4}
    "repeat_purchase_rate_90d": Fraction(
        1, 2
    ),  # C2 repeats (O4 within 90 d of O3); C1's 2nd order cancelled
    "cohort_retention_rate": Fraction(1, 2),  # Jan cohort {C1, C2}; Feb active: C2
    "customer_nmv_12m": None,  # nobody has 12 months observed -> NULL, not 0
    "gross_margin_rate": Fraction(24, 50),  # kept L2 (10), L4 (4), L5 (10) / (20 + 10 + 20)
    "cancellation_rate": Fraction(1, 4),
    "return_rate": Fraction(1, 3),  # L1 of mature delivered {L1, L2, L4}
    "on_time_delivery_rate": Fraction(1, 2),  # SH1, SH3 of due {SH1..SH4}
    "avg_delivery_days": (Decimal("2.989583") + Decimal("5.906250") + Decimal("4")) / 3,
    # Both sellers are below 20 lines, so the KPI is NULL for each and the pooled value is NULL
    # (not 0). Their raw defect counts (L1 fault return, L2 late + negative review, L3 single-seller
    # out-of-stock) are checked in test_seller_month_and_risk.
    "seller_defect_rate": None,
}


@pytest.fixture(scope="module")
def micro_mart(app_engine: Engine, tmp_path_factory: pytest.TempPathFactory) -> Engine:
    raw = tmp_path_factory.mktemp("micro_raw")
    (raw / "micro").mkdir()
    (raw / "micro" / "manifest.json").write_text(
        json.dumps(
            {
                "run_id": "micro",
                "dataset_fingerprint": "micro-fp",
                "profile": "micro",
                "seed": 0,
                "time_window": {
                    "start": "2024-01-01",
                    "end": "2024-04-30",
                    "snapshot_ts": "2024-05-01T00:00:00+00:00",
                },
            }
        ),
        encoding="utf-8",
    )
    with app_engine.begin() as conn:
        conn.exec_driver_sql("TRUNCATE " + ", ".join(f"core.{t}" for t in reversed(TABLE_ORDER)))
        for table in TABLE_ORDER:
            for row in ROWS[table]:
                marks = ", ".join(f":p{i}" for i in range(len(row)))
                conn.execute(
                    text(f"INSERT INTO core.{table} VALUES ({marks})"),
                    {f"p{i}": v for i, v in enumerate(row)},
                )
        conn.execute(
            text(
                "INSERT INTO ops.pipeline_runs (run_id, command, status, dataset_fingerprint, completed_at, rows_loaded) "
                "VALUES ('micro', 'load', 'succeeded', 'micro-fp', now(), 0)"
            )
        )
    run_transform(app_engine, raw)
    return app_engine


def as_dec(v: object) -> Decimal | None:
    if v is None:
        return None
    if isinstance(v, Fraction):
        return Decimal(v.numerator) / Decimal(v.denominator)
    return Decimal(str(v))


@pytest.mark.parametrize("kpi_id", list(EXPECTED))
def test_hand_computed_kpi(micro_mart: Engine, kpi_id: str) -> None:
    actual = sql_summary(micro_mart)[kpi_id].value
    expected = as_dec(EXPECTED[kpi_id])
    if expected is None:
        assert actual is None
    else:
        assert abs(Decimal(actual) - expected) < Decimal("1e-6"), (actual, expected)


def test_reference_matches_on_micro(micro_mart: Engine) -> None:
    assert kpi_mismatches(micro_mart) == []


def q(engine: Engine, sql: str) -> list:  # type: ignore[type-arg]
    with engine.connect() as conn:
        return list(conn.execute(text(sql)).all())


def test_multi_seller_order_and_shipments(micro_mart: Engine) -> None:
    assert q(
        micro_mart,
        "SELECT line_count, seller_count, gmv, nmv FROM mart.fct_orders WHERE order_id = 1",
    ) == [(2, 2, Decimal("40.00"), Decimal("29.00"))]
    assert q(micro_mart, "SELECT count(*) FROM mart.fct_shipments WHERE order_id = 1") == [(2,)]
    assert q(
        micro_mart, "SELECT shipment_id, is_on_time, is_late FROM mart.fct_shipments ORDER BY 1"
    ) == [(1, True, False), (2, False, True), (3, True, False), (4, False, True)]


def test_line_flags(micro_mart: Engine) -> None:
    rows = q(
        micro_mart,
        "SELECT order_item_id, refund_amount_completed, nmv_amount, is_kept_line, is_late_handling, "
        "is_seller_fault_return, has_negative_verified_review, is_seller_fault_cancellation, "
        "is_defect FROM mart.fct_order_items ORDER BY 1",
    )
    assert rows == [
        (1, Decimal("9.00"), Decimal("9.00"), False, False, True, False, False, True),
        (2, Decimal("0.00"), Decimal("20.00"), True, True, False, True, False, True),
        (3, Decimal("0.00"), Decimal("0.00"), False, False, False, False, True, True),
        (4, Decimal("0.00"), Decimal("10.00"), True, False, False, False, False, False),
        (5, Decimal("0.00"), Decimal("20.00"), True, False, False, False, False, False),
    ]


def test_attribution_rows(micro_mart: Engine) -> None:
    assert q(
        micro_mart,
        "SELECT order_id, attribution_reason, attributed_session_id FROM mart.fct_orders ORDER BY 1",
    ) == [(1, "attributed", 1), (2, "attributed", 1), (3, "attributed", 2), (4, "no_session", None)]
    assert q(
        micro_mart,
        "SELECT session_id, is_eligible, attributed_order_count, is_converted, resolved_customer_id "
        "FROM mart.fct_sessions ORDER BY 1",
    ) == [
        (1, True, 2, True, 1),
        (2, True, 1, True, 2),
        (3, False, 0, False, None),
        (4, True, 0, False, 2),
        (5, True, 0, False, 1),
    ]


def test_cohort_triangle(micro_mart: Engine) -> None:
    rows = q(
        micro_mart,
        "SELECT months_since_first_order, is_fully_observed, active_customers, retention_rate "
        "FROM mart.agg_customer_cohorts ORDER BY 1",
    )
    assert [(n, obs, act) for n, obs, act, _ in rows] == [
        (0, True, 2),
        (1, True, 1),
        (2, True, 0),
        (3, True, 0),
        (4, False, None),
    ]
    assert rows[4][3] is None  # May is not fully observed: NULL, never 0


def test_seller_month_and_risk(micro_mart: Engine) -> None:
    assert q(
        micro_mart,
        "SELECT lines, gmv, defect_lines, seller_defect_rate FROM mart.agg_seller_monthly "
        "WHERE seller_id = 1 AND month_start = '2024-01-01'",
    ) == [(3, Decimal("35.00"), 2, None)]
    assert q(
        micro_mart,
        "SELECT seller_id, snapshot_date::text, lines, defect_lines, risk_tier "
        "FROM mart.seller_risk_rule_tiers ORDER BY 1",
    ) == [
        (1, "2024-05-01", 3, 2, "insufficient_data"),
        (2, "2024-05-01", 2, 1, "insufficient_data"),
    ]


def test_naive_join_would_fan_out(micro_mart: Engine) -> None:
    """A naive orders x lines x shipments join inflates money. The mart's grain-controlled GMV doesn't."""
    naive = q(
        micro_mart,
        "SELECT sum(o.total_amount) FROM core.orders o JOIN core.order_items i USING (order_id) "
        "JOIN core.shipments s ON s.order_id = o.order_id",
    )[0][0]
    assert naive == Decimal("38.00") * 4 + Decimal("10.00") + Decimal(
        "20.00"
    )  # O1 counted 2 lines x 2 shipments
    assert q(micro_mart, "SELECT sum(gmv), sum(total_amount) FROM mart.fct_orders") == [
        (Decimal("75.00"), Decimal("73.00"))
    ]
    assert q(
        micro_mart,
        "SELECT count(*) FROM mart.fct_reviews r JOIN mart.fct_order_items i USING (order_item_id)",
    ) == [(2,)]


# ---------------------------------------------------------------- Phase 5A customer analytics (hand-computed)
def test_customer_asof_hand_computed(micro_mart: Engine) -> None:
    rows = q(
        micro_mart,
        "SELECT asof_date::text, customer_id, recency_days, tenure_days, frequency, orders, "
        "merchandise_value, r_score, f_score, m_score, segment, churn_state "
        "FROM mart.agg_customer_asof ORDER BY 1, 2",
    )
    assert rows == [
        # Feb 1: O2 (same session as O1) was cancelled on Jan 10 -> C1 has 1 occasion; both are new
        ("2024-02-01", 1, 21, 21, 1, 1, Decimal("38.00"), 5, 1, 3, "new", "immature"),
        ("2024-02-01", 2, 11, 11, 1, 1, Decimal("10.00"), 5, 1, 1, "new", "immature"),
        ("2024-03-01", 1, 50, 50, 1, 1, Decimal("38.00"), 4, 1, 3, "new", "immature"),
        ("2024-03-01", 2, 4, 40, 2, 2, Decimal("30.00"), 5, 2, 1, "new", "immature"),
        ("2024-04-01", 1, 81, 81, 1, 1, Decimal("38.00"), 4, 1, 3, "new", "immature"),
        ("2024-04-01", 2, 35, 71, 2, 2, Decimal("30.00"), 5, 2, 1, "new", "immature"),
        # May 1: C1 recency 111 (R3, F1) -> needs_attention; C2 recency 65 (R4, F2) -> potential_loyalist
        ("2024-05-01", 1, 111, 111, 1, 1, Decimal("38.00"), 3, 1, 3, "needs_attention", "immature"),
        (
            "2024-05-01",
            2,
            65,
            101,
            2,
            2,
            Decimal("30.00"),
            4,
            2,
            1,
            "potential_loyalist",
            "immature",
        ),
    ]


def test_customer_occasions_labels_profile_hand_computed(micro_mart: Engine) -> None:
    assert q(
        micro_mart,
        "SELECT order_id, occasion_id, orders_in_group FROM mart.bridge_order_occasion ORDER BY 1",
    ) == [(1, 1, 2), (2, 1, 2), (3, 3, 1), (4, 4, 1)]  # O1+O2 share session 1; O4 has no session
    assert q(
        micro_mart,
        "SELECT occasion_id, customer_id, order_ids, occasion_seq FROM mart.fct_purchase_occasions ORDER BY 1",
    ) == [
        (1, 1, [1], 1),
        (3, 2, [3], 1),
        (4, 2, [4], 2),
    ]  # cancelled O2 isn't a data-end occasion member
    gap = q(micro_mart, "SELECT gap_days FROM mart.fct_purchase_intervals WHERE occasion_id = 3")[
        0
    ][0]
    assert abs(gap - (Decimal(35) + Decimal("20.5") / 24)) < Decimal(
        "1e-9"
    )  # Jan 20 12:30 -> Feb 25 09:00
    assert q(
        micro_mart,
        "SELECT count(*), count(*) FILTER (WHERE is_label_mature), count(churned_within_h) "
        "FROM mart.customer_churn_labels",
    ) == [(8, 0, 0)]  # T + 180 d > snapshot: all NULL
    assert q(
        micro_mart,
        "SELECT customer_id, occasions, nmv_total, merchandise_total, first_occasion_nmv, repeat_nmv, "
        "segment_at_snapshot FROM mart.agg_customer_profile ORDER BY 1",
    ) == [
        (
            1,
            1,
            Decimal("29.00"),
            Decimal("38.00"),
            Decimal("29.00"),
            Decimal("0.00"),
            "needs_attention",
        ),
        (
            2,
            2,
            Decimal("30.00"),
            Decimal("30.00"),
            Decimal("10.00"),
            Decimal("20.00"),
            "potential_loyalist",
        ),
    ]
    assert q(
        micro_mart,
        "SELECT month_start::text, active_customers, new_customers, returning_customers, occasions "
        "FROM mart.agg_customer_activity_monthly ORDER BY 1",
    ) == [
        ("2024-01-01", 2, 2, 0, 2),
        ("2024-02-01", 1, 0, 1, 1),
        ("2024-03-01", 0, 0, 0, 0),
        ("2024-04-01", 0, 0, 0, 0),
    ]
