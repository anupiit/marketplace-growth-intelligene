"""Phase 5A customer analytics on the generated small run: parity, leakage, rules, permissions."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import pandas as pd
import pytest
from sqlalchemy import Engine, text

from mgip.pipeline.loader import load_run
from mgip.pipeline.transform import run_transform
from tests.integration.customer_helpers import customer_mismatches

pytestmark = pytest.mark.integration


@pytest.fixture(scope="module")
def built(app_engine: Engine, validated_run: Path, workspace: dict[str, Path]) -> Iterator[Engine]:
    load_run(validated_run, app_engine, workspace["processed"])
    run_transform(app_engine, workspace["raw"])
    yield app_engine
    load_run(validated_run, app_engine, workspace["processed"])
    run_transform(app_engine, workspace["raw"])


def df(engine: Engine, q: str) -> pd.DataFrame:
    with engine.connect() as conn:
        return pd.read_sql(text(q), conn, coerce_float=False)


def test_sql_matches_independent_python_reference(built: Engine) -> None:
    problems, ref = customer_mismatches(built)
    assert problems == []
    assert len(ref["asof"]) > 1000


def test_parity_check_detects_corruption(built: Engine, workspace: dict[str, Path]) -> None:
    with built.begin() as conn:
        conn.execute(
            text(
                "UPDATE mart.agg_customer_asof SET m_score = CASE WHEN m_score = 5 THEN 4 ELSE 5 END "
                "WHERE customer_id = (SELECT min(customer_id) FROM mart.agg_customer_asof)"
            )
        )
    try:
        problems, _ = customer_mismatches(built)
        assert "asof.m_score" in problems
    finally:
        run_transform(built, workspace["raw"])


def test_every_buyer_has_exactly_one_segment_and_state(built: Engine) -> None:
    x = df(
        built,
        "SELECT asof_date, count(*) n, count(DISTINCT customer_id) u, count(segment) s, count(churn_state) c "
        "FROM mart.agg_customer_asof GROUP BY 1",
    )
    assert (x["n"] == x["u"]).all() and (x["n"] == x["s"]).all() and (x["n"] == x["c"]).all()
    seg = set(df(built, "SELECT DISTINCT segment FROM mart.agg_customer_asof")["segment"])
    assert seg <= {
        "new",
        "lost",
        "at_risk",
        "champions",
        "loyal",
        "potential_loyalist",
        "needs_attention",
    }
    assert len(seg) >= 5


def test_immature_customers_never_churned_and_labels_null_when_immature(built: Engine) -> None:
    bad = df(
        built,
        "SELECT count(*) n FROM mart.agg_customer_asof WHERE churn_state = 'observed_churned' "
        "AND tenure_days < (SELECT inactivity_horizon_days FROM mart.customer_params)",
    )["n"][0]
    assert bad == 0
    imm = df(
        built,
        "SELECT count(*) FILTER (WHERE NOT is_label_mature) n, count(*) FILTER (WHERE NOT is_label_mature "
        "AND (churned_within_h IS NOT NULL OR reactivated_within_h IS NOT NULL)) bad FROM mart.customer_churn_labels",
    )
    assert imm["n"][0] > 0 and imm["bad"][0] == 0


def test_churn_is_reversible(built: Engine) -> None:
    """Some customers observed_churned at T come back: reactivation is represented, not hidden."""
    r = df(
        built,
        "SELECT count(*) FILTER (WHERE reactivated_within_h) n FROM mart.customer_churn_labels",
    )["n"][0]
    m = df(built, "SELECT sum(reactivated_customers) n FROM mart.agg_customer_activity_monthly")[
        "n"
    ][0]
    assert r > 0 and m > 0


def test_occasions_group_only_with_session_evidence(built: Engine) -> None:
    x = df(
        built,
        "SELECT b.orders_in_group, o.is_attributed FROM mart.bridge_order_occasion b JOIN mart.fct_orders o USING (order_id) "
        "WHERE b.orders_in_group > 1",
    )
    assert len(x) > 0 and x["is_attributed"].all()
    n = df(
        built,
        "SELECT count(*) n FROM mart.bridge_order_occasion b JOIN mart.fct_orders o USING (order_id) "
        "WHERE NOT o.is_attributed AND b.occasion_id <> b.order_id",
    )["n"][0]
    assert n == 0


ASOF_COLS = (
    "asof_date, customer_id, first_occasion_ts, last_occasion_ts, tenure_days, recency_days, frequency, orders, "
    "merchandise_value, r_score, f_score, m_score, segment, churn_state, primary_category_id, "
    "primary_category_share, category_count"
)


def test_future_events_cannot_change_past_customer_snapshots(
    built: Engine, workspace: dict[str, Path]
) -> None:
    dates = df(built, "SELECT DISTINCT asof_date FROM mart.agg_customer_asof ORDER BY 1")[
        "asof_date"
    ].tolist()
    t = str(dates[len(dates) // 2])
    past = df(
        built,
        f"SELECT {ASOF_COLS} FROM mart.agg_customer_asof WHERE asof_date <= DATE '{t}' ORDER BY 1, 2",
    )
    labels_before = df(
        built,
        f"SELECT * FROM mart.customer_churn_labels WHERE asof_date <= DATE '{t}' ORDER BY 1, 2",
    )
    with built.begin() as conn:  # delete every order (and its dependants) placed on/after T
        conn.execute(
            text(
                "DELETE FROM core.reviews WHERE order_item_id IN (SELECT i.order_item_id FROM core.order_items i "
                "JOIN core.orders o USING (order_id) WHERE o.order_ts >= CAST(:t AS timestamptz))"
            ),
            {"t": t},
        )
        removed = conn.execute(
            text("DELETE FROM core.orders WHERE order_ts >= CAST(:t AS timestamptz)"), {"t": t}
        ).rowcount
        conn.execute(
            text(
                "UPDATE core.returns SET return_status = 'rejected', refund_amount = NULL, received_ts = NULL, "
                "approved_ts = NULL, refunded_ts = NULL, rejected_ts = requested_ts"
            )
        )
    assert removed > 0
    run_transform(built, workspace["raw"])
    after = df(
        built,
        f"SELECT {ASOF_COLS} FROM mart.agg_customer_asof WHERE asof_date <= DATE '{t}' ORDER BY 1, 2",
    )
    pd.testing.assert_frame_equal(
        past, after
    )  # features incl. m quintiles and category preference unchanged
    labels_after = df(
        built,
        f"SELECT * FROM mart.customer_churn_labels WHERE asof_date <= DATE '{t}' ORDER BY 1, 2",
    )
    assert not labels_before.equals(labels_after), "forward labels must reflect the removed future"


def test_zero_value_buyer_scores_m1_in_sql(built: Engine, workspace: dict[str, Path]) -> None:
    """Refinement A: a buyer whose as-of value is 0 (100% discounted) gets m_score 1 at every T."""
    cid = int(
        df(
            built,
            "SELECT customer_id FROM core.orders GROUP BY customer_id "
            "HAVING count(*) >= 2 ORDER BY customer_id LIMIT 1",
        )["customer_id"].iloc[0]
    )
    with built.begin() as conn:  # fully discount every line and order of this customer
        params = {"c": cid}
        conn.execute(
            text(
                "UPDATE core.returns SET return_status = 'rejected', refund_amount = NULL, received_ts = NULL, "
                "approved_ts = NULL, refunded_ts = NULL, rejected_ts = requested_ts "
                "WHERE order_item_id IN (SELECT i.order_item_id FROM core.order_items i "
                "JOIN core.orders o USING (order_id) WHERE o.customer_id = :c)"
            ),
            params,
        )
        conn.execute(
            text(
                "UPDATE core.order_items i SET discount_amount = i.quantity * i.unit_price, line_total = 0 "
                "FROM core.orders o WHERE o.order_id = i.order_id AND o.customer_id = :c"
            ),
            params,
        )
        conn.execute(
            text(
                "UPDATE core.orders SET discount_amount = items_subtotal, "
                "total_amount = shipping_fee + tax_amount WHERE customer_id = :c"
            ),
            params,
        )
    run_transform(built, workspace["raw"])  # all mart assertions must still pass
    rows = df(
        built,
        "SELECT merchandise_value, is_nonpositive_value, m_score, primary_category_share "
        f"FROM mart.agg_customer_asof WHERE customer_id = {cid}",
    )
    assert len(rows) > 0
    assert (rows["merchandise_value"] == 0).all()
    assert rows["is_nonpositive_value"].all()
    assert (rows["m_score"] == 1).all()
    assert rows["primary_category_share"].isna().all()
    others = df(
        built,
        "SELECT asof_date, min(m_score) lo, max(m_score) hi FROM mart.agg_customer_asof "
        f"WHERE NOT is_nonpositive_value AND customer_id <> {cid} GROUP BY 1",
    )
    assert (others["lo"] == 1).all() and (others["hi"] == 5).all(), "positive buyers keep 1..5"
    prof = df(
        built, f"SELECT is_nonpositive_nmv FROM mart.agg_customer_profile WHERE customer_id = {cid}"
    )
    assert bool(prof["is_nonpositive_nmv"].iloc[0])
    problems, _ = customer_mismatches(built)
    assert not problems, problems


def test_customer_sql_uses_no_lifetime_or_truth_fields() -> None:
    root = Path(__file__).resolve().parents[2]
    asof_sql = (root / "sql" / "marts" / "51_customer_asof.sql").read_text(encoding="utf-8")
    # Feature computation = the INSERT ... SELECT body (the FK clause legitimately names dim_customer)
    body = asof_sql.split("INSERT INTO", 1)[1].split("ALTER TABLE", 1)[0]
    for field in (
        "non_cancelled_order_count",
        "second_order_ts",
        "first_order_ts",
        "placed_order_count",
        "has_repeat_within_90d",
        "is_nmv_12m_eligible",
        "dim_customer",
    ):
        assert field not in body, field
    for path in [
        *(root / "src" / "mgip" / "analytics" / "customer").glob("*.py"),
        *(root / "sql" / "marts").glob("5*_customer*.sql"),
    ]:
        assert "_truth" not in path.read_text(encoding="utf-8"), path.name


@pytest.mark.parametrize("role", ["bi", "agent"])
def test_consumers_read_customer_mart_only(
    built: Engine, role: str, request: pytest.FixtureRequest
) -> None:
    from sqlalchemy.exc import DBAPIError  # noqa: PLC0415

    engine: Engine = request.getfixturevalue(f"{role}_engine")
    with engine.connect() as conn:
        assert (
            conn.execute(text("SELECT count(*) FROM mart.v_customer_segment_summary")).scalar_one()
            > 0
        )
    with pytest.raises(DBAPIError), engine.begin() as conn:
        conn.execute(text("UPDATE mart.agg_customer_asof SET segment = 'x'"))
