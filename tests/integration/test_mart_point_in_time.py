"""Historical seller-risk snapshots must be immune to events that happen after them (Phase 5B).

Returns carry a dated lifecycle (core-2.1.0): approved_ts, rejected_ts, received_ts, refunded_ts.
A return event is observable at snapshot T only if its timestamp is strictly before T. Every test
changes ONLY information that lies in the future of a chosen snapshot S (or sets up a baseline
first), rebuilds the mart, and compares seller_risk_rule_tiers. Legacy (lifecycle_version 1)
behaviour is tested in test_return_lifecycle_db.py.
"""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pandas as pd
import pytest
from sqlalchemy import Engine, text

from mgip.pipeline.loader import load_run
from mgip.pipeline.quality import run_quality
from mgip.pipeline.transform import run_transform

pytestmark = pytest.mark.integration

RISK_COLS = (
    "seller_id, snapshot_date, lines, defect_lines, seller_fault_cancel_lines, late_handling_lines, "
    "seller_fault_return_lines, verified_reviews, seller_defect_rate, seller_cancellation_rate, "
    "late_handling_rate, seller_fault_return_rate, avg_verified_rating, risk_tier, breached_high, "
    "breached_medium"
)
FAULT = "('damaged', 'not_as_described', 'wrong_item')"


def risk_rows(engine: Engine, where: str = "true") -> pd.DataFrame:
    with engine.connect() as conn:
        df = pd.read_sql(
            text(
                f"SELECT {RISK_COLS} FROM mart.seller_risk_rule_tiers WHERE {where} "
                "ORDER BY snapshot_date, seller_id"
            ),
            conn,
            coerce_float=False,
        )
    df["breached_high"] = df["breached_high"].map(tuple)
    df["breached_medium"] = df["breached_medium"].map(tuple)
    return df


def execute(engine: Engine, *statements: tuple[str, dict[str, Any]]) -> list[int]:
    with engine.begin() as conn:
        return [conn.execute(text(sql), params).rowcount for sql, params in statements]


@pytest.fixture(scope="module")
def built(app_engine: Engine, validated_run: Path, workspace: dict[str, Path]) -> Iterator[Engine]:
    load_run(validated_run, app_engine, workspace["processed"])
    run_transform(app_engine, workspace["raw"])
    yield app_engine
    load_run(validated_run, app_engine, workspace["processed"])  # restore for other modules
    run_transform(app_engine, workspace["raw"])


@pytest.fixture
def mutable(
    built: Engine, validated_run: Path, workspace: dict[str, Path]
) -> Iterator[tuple[Engine, Path]]:
    """A built mart that each test may mutate; clean data is restored afterwards."""
    yield built, workspace["raw"]
    load_run(validated_run, built, workspace["processed"])
    run_transform(built, workspace["raw"])


def snapshots(engine: Engine) -> list[str]:
    with engine.connect() as conn:
        dates = conn.execute(
            text("SELECT DISTINCT snapshot_date FROM mart.seller_risk_rule_tiers ORDER BY 1")
        ).scalars()
        return [str(d) for d in dates]


def mid_snapshot(engine: Engine) -> str:
    dates = snapshots(engine)
    assert len(dates) >= 4
    return dates[len(dates) // 2]


def overlap_fault_return(engine: Engine, s: str) -> dict[str, Any]:
    """A seller-fault return whose line sits in the windows of S AND of the next snapshot."""
    with engine.connect() as conn:
        row = conn.execute(
            text(
                "SELECT r.return_id, i.seller_id, i.delivered_ts FROM mart.fct_returns r "
                "JOIN mart.fct_order_items i USING (order_item_id) "
                "JOIN mart.seller_risk_rule_tiers a ON a.seller_id = i.seller_id "
                "  AND a.snapshot_date = CAST(:s AS date) "
                "JOIN mart.seller_risk_rule_tiers b ON b.seller_id = i.seller_id "
                "  AND b.snapshot_date = CAST(:s AS date) + interval '1 month' "
                "WHERE r.is_seller_fault AND i.order_ts >= b.window_start AND i.order_ts < a.window_end "
                "  AND i.delivered_ts < CAST(:s AS timestamptz) - interval '2 days' "
                "ORDER BY r.return_id LIMIT 1"
            ),
            {"s": s},
        ).one()
    return dict(row._mapping)


def make_pending(engine: Engine, return_id: int, s: str) -> None:
    """Baseline set-up: the return is requested one day before S and still undecided."""
    execute(
        engine,
        (
            "UPDATE core.returns SET requested_ts = CAST(:s AS timestamptz) - interval '1 day', "
            "return_status = 'requested', approved_ts = NULL, rejected_ts = NULL, received_ts = NULL, "
            "refunded_ts = NULL, refund_amount = NULL WHERE return_id = :r",
            {"s": s, "r": return_id},
        ),
    )


def fault_lines(engine: Engine, seller_id: int, snapshot: str) -> int:
    df = risk_rows(engine, f"seller_id = {int(seller_id)} AND snapshot_date = DATE '{snapshot}'")
    return int(df["seller_fault_return_lines"].iloc[0])


# ---------------------------------------------------------------------------------------------
def test_future_events_cannot_change_past_snapshots(mutable: tuple[Engine, Path]) -> None:
    """Historical invariance: every return/review/shipment event at or after S is changed."""
    engine, raw = mutable
    s = mid_snapshot(engine)
    past_before = risk_rows(engine, f"snapshot_date <= DATE '{s}'")
    final_before = risk_rows(engine, "snapshot_date = (SELECT snapshot_date FROM mart.kpi_params)")
    p = {"s": s}
    counts = execute(
        engine,
        ("DELETE FROM core.reviews WHERE review_ts >= CAST(:s AS timestamptz)", p),
        ("DELETE FROM core.returns WHERE requested_ts >= CAST(:s AS timestamptz)", p),
        # undecided at S (decision later or never) -> rejected one hour after S
        (
            "UPDATE core.returns SET return_status = 'rejected', "
            "rejected_ts = CAST(:s AS timestamptz) + interval '1 hour', approved_ts = NULL, "
            "received_ts = NULL, refunded_ts = NULL, refund_amount = NULL "
            "WHERE coalesce(approved_ts, rejected_ts, CAST(:s AS timestamptz)) >= CAST(:s AS timestamptz)",
            p,
        ),
        # approved before S, received later -> the future receipt (and refund) never happen
        (
            "UPDATE core.returns SET return_status = 'approved', received_ts = NULL, refunded_ts = NULL, "
            "refund_amount = NULL WHERE approved_ts < CAST(:s AS timestamptz) "
            "AND received_ts >= CAST(:s AS timestamptz)",
            p,
        ),
        # received before S, refunded later -> the future refund never happens
        (
            "UPDATE core.returns SET return_status = 'received', refunded_ts = NULL, refund_amount = NULL "
            "WHERE received_ts < CAST(:s AS timestamptz) AND refunded_ts >= CAST(:s AS timestamptz)",
            p,
        ),
        (
            "UPDATE core.shipments SET shipped_ts = shipped_ts + interval '1 day', "
            "delivered_ts = delivered_ts + interval '1 day' WHERE shipped_ts >= CAST(:s AS timestamptz)",
            p,
        ),
    )
    assert counts[2] > 0, "some returns must be undecided at S"
    run_transform(engine, raw)
    pd.testing.assert_frame_equal(past_before, risk_rows(engine, f"snapshot_date <= DATE '{s}'"))
    final_after = risk_rows(engine, "snapshot_date = (SELECT snapshot_date FROM mart.kpi_params)")
    assert not final_before.equals(final_after), "mutation must be visible at the data-end snapshot"


def test_future_rejection_does_not_change_past_snapshot(mutable: tuple[Engine, Path]) -> None:
    """A return pending at S that is rejected after S: identical at S, excluded afterwards."""
    engine, raw = mutable
    s = mid_snapshot(engine)
    ret = overlap_fault_return(engine, s)
    make_pending(engine, ret["return_id"], s)
    run_transform(engine, raw)
    before = risk_rows(engine, f"snapshot_date <= DATE '{s}'")
    next_snap = str((pd.Timestamp(s) + pd.DateOffset(months=1)).date())
    next_before = fault_lines(engine, ret["seller_id"], next_snap)
    execute(
        engine,
        (
            "UPDATE core.returns SET return_status = 'rejected', "
            "rejected_ts = CAST(:s AS timestamptz) + interval '1 hour' WHERE return_id = :r",
            {"s": s, "r": ret["return_id"]},
        ),
    )
    run_transform(engine, raw)
    pd.testing.assert_frame_equal(before, risk_rows(engine, f"snapshot_date <= DATE '{s}'"))
    assert fault_lines(engine, ret["seller_id"], next_snap) == next_before - 1, (
        "the rejection is observable at the next snapshot"
    )


def test_pending_return_counts_until_its_rejection_is_observable(
    mutable: tuple[Engine, Path],
) -> None:
    """Pending at T = a non-rejected request at T (counts). Rejected before T = excluded at T."""
    engine, raw = mutable
    s = mid_snapshot(engine)
    ret = overlap_fault_return(engine, s)
    make_pending(engine, ret["return_id"], s)
    run_transform(engine, raw)
    pending_count = fault_lines(engine, ret["seller_id"], s)
    execute(
        engine,
        (
            "UPDATE core.returns SET return_status = 'rejected', "
            "rejected_ts = CAST(:s AS timestamptz) - interval '12 hours' WHERE return_id = :r",
            {"s": s, "r": ret["return_id"]},
        ),
    )
    run_transform(engine, raw)
    assert fault_lines(engine, ret["seller_id"], s) == pending_count - 1


def test_future_refund_timestamp_does_not_change_results(mutable: tuple[Engine, Path]) -> None:
    """Refunds are not a risk input: moving refunds after S changes nothing, at any snapshot."""
    engine, raw = mutable
    s = mid_snapshot(engine)
    before = risk_rows(engine)
    (moved,) = execute(
        engine,
        (
            "UPDATE core.returns SET refunded_ts = CAST(:s AS timestamptz) + interval '1 day' "
            "WHERE refunded_ts < CAST(:s AS timestamptz)",
            {"s": s},
        ),
    )
    assert moved > 0
    run_transform(engine, raw)
    pd.testing.assert_frame_equal(before, risk_rows(engine))


def test_future_request_does_not_change_past_snapshots(mutable: tuple[Engine, Path]) -> None:
    """A seller-fault request added after S: identical up to S, counted at the data end."""
    engine, raw = mutable
    s = mid_snapshot(engine)
    with engine.connect() as conn:
        line = conn.execute(
            text(
                "SELECT i.order_item_id, i.seller_id, i.delivered_ts FROM mart.fct_order_items i "
                "JOIN mart.seller_risk_rule_tiers t ON t.seller_id = i.seller_id "
                " AND t.snapshot_date = (SELECT snapshot_date FROM mart.kpi_params) "
                "WHERE i.order_ts >= t.window_start AND i.order_ts < t.window_end AND i.is_delivered "
                "  AND NOT EXISTS (SELECT 1 FROM core.returns r WHERE r.order_item_id = i.order_item_id) "
                "ORDER BY i.order_item_id LIMIT 1"
            )
        ).one()
        next_id = conn.execute(text("SELECT max(return_id) + 1 FROM core.returns")).scalar_one()
    final = str(
        risk_rows(engine, "snapshot_date = (SELECT snapshot_date FROM mart.kpi_params)")[
            "snapshot_date"
        ].iloc[0]
    )[:10]
    before = risk_rows(engine, f"snapshot_date <= DATE '{s}'")
    final_before = fault_lines(engine, line.seller_id, final)
    requested = max(pd.Timestamp(line.delivered_ts), pd.Timestamp(s, tz="UTC")) + pd.Timedelta(
        hours=1
    )
    execute(
        engine,
        (
            "INSERT INTO core.returns (return_id, order_item_id, requested_ts, return_reason, "
            "return_status, refund_amount, received_ts, approved_ts, rejected_ts, refunded_ts, "
            "lifecycle_version) VALUES (:id, :item, :ts, 'damaged', 'requested', NULL, NULL, NULL, "
            "NULL, NULL, 2)",
            {"id": next_id, "item": line.order_item_id, "ts": requested},
        ),
    )
    run_transform(engine, raw)
    pd.testing.assert_frame_equal(before, risk_rows(engine, f"snapshot_date <= DATE '{s}'"))
    assert fault_lines(engine, line.seller_id, final) == final_before + 1


def test_fault_returns_follow_the_observability_rule(built: Engine) -> None:
    """Assertion 24 recounts component (c) independently; at the data end it equals final status."""
    result = run_quality(built)
    assert result.passed, [f"{r['family']}/{r['name']}" for r in result.failed]
    with built.connect() as conn:
        final = conn.execute(
            text(
                "SELECT count(*) FROM mart.seller_risk_rule_tiers t JOIN mart.kpi_params p ON true "
                "WHERE t.snapshot_date = p.snapshot_date AND t.seller_fault_return_lines <> ("
                "  SELECT count(*) FROM mart.fct_order_items i WHERE i.seller_id = t.seller_id "
                "  AND i.order_ts >= t.window_start AND i.order_ts < t.window_end "
                "  AND i.seller_fault_return_ts < t.snapshot_date)"
            )
        ).scalar_one()
        dated = conn.execute(
            text(
                f"SELECT count(*) FROM mart.fct_returns WHERE lifecycle_version = 2 "
                f"AND return_reason IN {FAULT}"
            )
        ).scalar_one()
    assert final == 0
    assert dated > 0, "the fixture run must carry full-lifecycle seller-fault returns"
