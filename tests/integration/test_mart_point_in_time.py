"""Historical seller-risk snapshots must be immune to events that happen after them.

The test mutates ONLY information that, at the chosen mid-history snapshot S, lies in the future:
  * every return's final status becomes 'rejected' (core has no rejection timestamp, so the
    rejection is indistinguishable from one that happened after S),
  * reviews and return requests posted at or after S are deleted,
  * shipments that shipped at or after S are delayed by one more day.
After rebuilding the mart, every risk row with snapshot_date <= S must be identical, and the
data-end snapshot must change (proof that the mutation was real).
"""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import pandas as pd
import pytest
from sqlalchemy import Engine, text

from mgip.pipeline.loader import load_run
from mgip.pipeline.transform import run_transform

pytestmark = pytest.mark.integration

RISK_COLS = (
    "seller_id, snapshot_date, lines, defect_lines, seller_fault_cancel_lines, late_handling_lines, "
    "seller_fault_return_lines, verified_reviews, seller_defect_rate, seller_cancellation_rate, "
    "late_handling_rate, seller_fault_return_rate, avg_verified_rating, risk_tier, breached_high, "
    "breached_medium"
)


def risk_rows(engine: Engine, where: str) -> pd.DataFrame:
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


@pytest.fixture(scope="module")
def built(app_engine: Engine, validated_run: Path, workspace: dict[str, Path]) -> Iterator[Engine]:
    load_run(validated_run, app_engine, workspace["processed"])
    run_transform(app_engine, workspace["raw"])
    yield app_engine
    load_run(validated_run, app_engine, workspace["processed"])  # restore for other modules
    run_transform(app_engine, workspace["raw"])


def mid_snapshot(engine: Engine) -> str:
    with engine.connect() as conn:
        dates = (
            conn.execute(
                text("SELECT DISTINCT snapshot_date FROM mart.seller_risk_rule_tiers ORDER BY 1")
            )
            .scalars()
            .all()
        )
    assert len(dates) >= 4
    return str(dates[len(dates) // 2])


def test_future_events_cannot_change_past_snapshots(
    built: Engine, workspace: dict[str, Path]
) -> None:
    s = mid_snapshot(built)
    past_before = risk_rows(built, f"snapshot_date <= DATE '{s}'")
    final_before = risk_rows(built, "snapshot_date = (SELECT snapshot_date FROM mart.kpi_params)")
    with built.begin() as conn:
        rejected = conn.execute(
            text(
                "UPDATE core.returns SET return_status = 'rejected', refund_amount = NULL, received_ts = NULL "
                "WHERE return_status <> 'rejected'"
            )
        ).rowcount
        conn.execute(
            text("DELETE FROM core.reviews WHERE review_ts >= CAST(:s AS timestamptz)"), {"s": s}
        )
        conn.execute(
            text("DELETE FROM core.returns WHERE requested_ts >= CAST(:s AS timestamptz)"), {"s": s}
        )
        conn.execute(
            text(
                "UPDATE core.shipments SET shipped_ts = shipped_ts + interval '1 day', "
                "delivered_ts = delivered_ts + interval '1 day' WHERE shipped_ts >= CAST(:s AS timestamptz)"
            ),
            {"s": s},
        )
    assert rejected > 0
    run_transform(built, workspace["raw"])
    past_after = risk_rows(built, f"snapshot_date <= DATE '{s}'")
    final_after = risk_rows(built, "snapshot_date = (SELECT snapshot_date FROM mart.kpi_params)")
    pd.testing.assert_frame_equal(past_before, past_after)
    assert not final_before.equals(final_after), "mutation must be visible at the data-end snapshot"


def test_final_status_used_only_at_data_end(built: Engine) -> None:
    """At historical snapshots, a seller-fault request counts whatever its (undated) final status."""
    with built.connect() as conn:
        hist = conn.execute(
            text(
                "SELECT count(*) FROM mart.seller_risk_rule_tiers t JOIN mart.kpi_params p ON true "
                "WHERE t.snapshot_date < p.snapshot_date AND t.seller_fault_return_lines <> ("
                "  SELECT count(*) FROM mart.fct_order_items i WHERE i.seller_id = t.seller_id "
                "  AND i.order_ts >= t.window_start AND i.order_ts < t.window_end "
                "  AND i.seller_fault_return_request_ts < t.snapshot_date)"
            )
        ).scalar_one()
        final = conn.execute(
            text(
                "SELECT count(*) FROM mart.seller_risk_rule_tiers t JOIN mart.kpi_params p ON true "
                "WHERE t.snapshot_date = p.snapshot_date AND t.seller_fault_return_lines <> ("
                "  SELECT count(*) FROM mart.fct_order_items i WHERE i.seller_id = t.seller_id "
                "  AND i.order_ts >= t.window_start AND i.order_ts < t.window_end "
                "  AND i.seller_fault_return_ts < t.snapshot_date)"
            )
        ).scalar_one()
    assert (hist, final) == (0, 0)
