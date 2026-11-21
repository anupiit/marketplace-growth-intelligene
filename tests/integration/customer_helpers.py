"""SQL vs independent-Python parity for the Phase 5A customer mart. Returns a list of mismatches."""

from __future__ import annotations

from decimal import Decimal
from typing import Any

import numpy as np
import pandas as pd
from sqlalchemy import Engine, text

from mgip.analytics.customer import reference as cref
from mgip.analytics.customer.config import load_customer_config
from tests.integration.mart_helpers import ref_params


def _sql(engine: Engine, q: str) -> pd.DataFrame:
    with engine.connect() as conn:
        conn.exec_driver_sql("SET TimeZone = 'UTC'")
        return pd.read_sql(text(q), conn, coerce_float=False)


def _cents(s: pd.Series) -> list[int]:
    return [int(Decimal(v) * 100) for v in s]


def _bools(s: pd.Series) -> list[bool | None]:
    return [None if v is None or (isinstance(v, float) and np.isnan(v)) else bool(v) for v in s]


def customer_mismatches(engine: Engine) -> tuple[list[str], dict[str, Any]]:  # noqa: PLR0915
    cfg = load_customer_config()
    ref = cref.compute_all(engine, ref_params(engine), cfg)
    problems: list[str] = []

    def check(name: str, ok: bool) -> None:
        if not ok:
            problems.append(name)

    # ---------------------------------------------------------------- as-of (point-in-time) table
    a_sql = _sql(engine, "SELECT * FROM mart.agg_customer_asof ORDER BY asof_date, customer_id")
    a_ref = ref["asof"].sort_values(["asof_date", "customer_id"]).reset_index(drop=True)
    check(f"asof row count sql={len(a_sql)} ref={len(a_ref)}", len(a_sql) == len(a_ref))
    if len(a_sql) == len(a_ref):
        check(
            "asof keys",
            (a_sql["asof_date"].tolist() == a_ref["asof_date"].tolist())
            and (a_sql["customer_id"].tolist() == a_ref["customer_id"].tolist()),
        )
        for col in (
            "tenure_days",
            "recency_days",
            "frequency",
            "orders",
            "r_score",
            "f_score",
            "m_score",
            "category_count",
            "primary_category_id",
        ):
            check(
                f"asof.{col}",
                (
                    a_sql[col].astype(np.int64).to_numpy() == a_ref[col].astype(np.int64).to_numpy()
                ).all(),
            )
        for col in ("segment", "churn_state"):
            check(f"asof.{col}", a_sql[col].tolist() == a_ref[col].tolist())
        check(
            "asof.merchandise_value",
            _cents(a_sql["merchandise_value"]) == a_ref["value_c"].astype(int).tolist(),
        )
        check(
            "asof.first/last ts",
            (
                pd.to_datetime(a_sql["first_occasion_ts"], utc=True).to_numpy()
                == a_ref["first_ts"].to_numpy()
            ).all()
            and (
                pd.to_datetime(a_sql["last_occasion_ts"], utc=True).to_numpy()
                == a_ref["last_ts"].to_numpy()
            ).all(),
        )
        share_ref = [
            None if v <= 0 else Decimal(int(tv)) / Decimal(int(v))
            for tv, v in zip(a_ref["top_v"], a_ref["value_c"], strict=True)
        ]
        check(
            "asof.primary_category_share",
            all(
                (x is None and y is None)
                or (x is not None and y is not None and abs(Decimal(x) - y) < Decimal("1e-15"))
                for x, y in zip(a_sql["primary_category_share"], share_ref, strict=True)
            ),
        )

    # ---------------------------------------------------------------- labels
    l_sql = _sql(engine, "SELECT * FROM mart.customer_churn_labels ORDER BY asof_date, customer_id")
    l_ref = ref["labels"].sort_values(["asof_date", "customer_id"]).reset_index(drop=True)
    check("labels rows", len(l_sql) == len(l_ref))
    if len(l_sql) == len(l_ref):
        check(
            "labels.is_label_mature",
            l_sql["is_label_mature"].tolist() == l_ref["is_label_mature"].tolist(),
        )
        for col in ("churned_within_h", "reactivated_within_h"):
            check(f"labels.{col}", _bools(l_sql[col]) == _bools(l_ref[col]))
        nxt_sql = pd.to_datetime(l_sql["next_occasion_ts"], utc=True)
        check(
            "labels.next_occasion_ts",
            nxt_sql.equals(pd.to_datetime(l_ref["next_occasion_ts"], utc=True)),
        )

    # ---------------------------------------------------------------- occasions
    o_sql = _sql(
        engine,
        "SELECT occasion_id, customer_id, order_count, merchandise, nmv, net_revenue, occasion_seq "
        "FROM mart.fct_purchase_occasions ORDER BY occasion_id",
    )
    o_ref = ref["occasions"].sort_values("occasion_id").reset_index(drop=True)
    check("occasions rows", len(o_sql) == len(o_ref))
    if len(o_sql) == len(o_ref):
        check(
            "occasions.ids",
            o_sql["occasion_id"].tolist() == o_ref["occasion_id"].astype(int).tolist(),
        )
        check(
            "occasions.order_count/seq",
            o_sql["order_count"].tolist() == o_ref["order_count"].tolist()
            and o_sql["occasion_seq"].tolist() == o_ref["occasion_seq"].tolist(),
        )
        check(
            "occasions.merchandise",
            _cents(o_sql["merchandise"]) == o_ref["merch_c"].astype(int).tolist(),
        )
        check("occasions.nmv", _cents(o_sql["nmv"]) == o_ref["nmv_c"].astype(int).tolist())
        check(
            "occasions.net_revenue",
            [int(Decimal(v) * 10**6) for v in o_sql["net_revenue"]]
            == o_ref["netrev_u"].astype(int).tolist(),
        )

    # ---------------------------------------------------------------- activity
    m_sql = _sql(engine, "SELECT * FROM mart.agg_customer_activity_monthly ORDER BY month_start")
    m_ref = ref["activity"]
    check("activity rows", len(m_sql) == len(m_ref))
    if len(m_sql) == len(m_ref):
        for col in (
            "active_customers",
            "new_customers",
            "reactivated_customers",
            "newly_churned_customers",
            "occasions",
            "orders",
        ):
            check(f"activity.{col}", m_sql[col].tolist() == m_ref[col].tolist())
        check("activity.nmv_new", _cents(m_sql["nmv_new"]) == m_ref["nmv_new_c"].tolist())
        check(
            "activity.nmv_returning",
            _cents(m_sql["nmv_returning"]) == m_ref["nmv_returning_c"].tolist(),
        )

    # ---------------------------------------------------------------- profile
    p_sql = _sql(engine, "SELECT * FROM mart.agg_customer_profile ORDER BY customer_id")
    p_ref = ref["profile"].sort_values("customer_id").reset_index(drop=True)
    check("profile rows", len(p_sql) == len(p_ref))
    if len(p_sql) == len(p_ref):
        for col in (
            "occasions",
            "orders",
            "tenure_days",
            "recency_days",
            "primary_category_id",
            "category_count",
            "registered_sessions",
            "registered_converted_sessions",
        ):
            check(
                f"profile.{col}",
                (
                    p_sql[col].astype(np.int64).to_numpy() == p_ref[col].astype(np.int64).to_numpy()
                ).all(),
            )
        check(
            "profile.nmv_total", _cents(p_sql["nmv_total"]) == p_ref["nmv_c"].astype(int).tolist()
        )
        check(
            "profile.merchandise_total",
            _cents(p_sql["merchandise_total"]) == p_ref["merch_c"].astype(int).tolist(),
        )
        check(
            "profile.first_occasion_nmv",
            _cents(p_sql["first_occasion_nmv"]) == p_ref["first_nmv_c"].astype(int).tolist(),
        )
        check(
            "profile.segment/state",
            p_sql["segment_at_snapshot"].tolist() == p_ref["segment_at_snapshot"].tolist()
            and p_sql["churn_state_at_snapshot"].tolist()
            == p_ref["churn_state_at_snapshot"].tolist(),
        )
        avg_items_ref = p_ref["items_sum"] / p_ref["orders"]
        check(
            "profile.avg_items_per_order",
            np.allclose(p_sql["avg_items_per_order"].astype(float), avg_items_ref, atol=1e-12),
        )
        med_sql = p_sql["median_gap_days"].astype(float)
        med_ref = p_ref["median_gap_days"].astype(float)
        check(
            "profile.median_gap_days",
            ((med_sql.isna() & med_ref.isna()) | ((med_sql - med_ref).abs() < 1e-9)).all(),
        )
    return problems, ref
