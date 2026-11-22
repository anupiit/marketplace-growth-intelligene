"""Parity of the mart in the MAIN database (DEV or FULL, whichever is loaded) with the Python
reference. Run after `mgip load` + `mgip transform`:   pytest -m dataset
"""

from __future__ import annotations

import pandas as pd
import pytest
from sqlalchemy import Engine, text

from mgip.analytics import attribution as attr
from mgip.analytics import kpi_reference as kref
from mgip.db.engine import get_engine
from mgip.pipeline.quality import run_quality
from tests.integration.mart_helpers import kpi_mismatches, ref_params

pytestmark = pytest.mark.dataset


@pytest.fixture(scope="module")
def main_engine() -> Engine:
    engine = get_engine("app")
    with engine.connect() as conn:
        if conn.execute(text("SELECT to_regclass('mart.v_kpi_summary')")).scalar_one() is None:
            pytest.skip("mart not built in the main database (run `mgip transform`)")
        run_id = conn.execute(text("SELECT run_id FROM mart.kpi_params")).scalar_one()
    print(f"\nchecking mart built from run {run_id}")
    return engine


@pytest.fixture(scope="module")
def core(main_engine: Engine) -> dict[str, pd.DataFrame]:
    return kref.load_core(main_engine)


def test_all_17_kpis_match_reference(main_engine: Engine) -> None:
    assert kpi_mismatches(main_engine) == []


def test_attribution_parity(main_engine: Engine, core: dict[str, pd.DataFrame]) -> None:
    rules = ref_params(main_engine).catalog.conversion_attribution
    a = attr.attribute_orders(core["sessions"], core["orders"], rules)
    s = attr.session_conversions(core["sessions"], a, rules)
    with main_engine.connect() as conn:
        so = pd.read_sql(text("SELECT order_id, attribution_reason FROM mart.fct_orders"), conn)
        ss = pd.read_sql(
            text(
                "SELECT session_id, is_eligible, is_converted, attributed_order_count, "
                "resolved_customer_id FROM mart.fct_sessions"
            ),
            conn,
        )
    m = a.merge(so, on="order_id", validate="one_to_one")
    assert (m["reason"] == m["attribution_reason"]).all()
    j = s.merge(ss, on="session_id", suffixes=("_ref", "_sql"), validate="one_to_one")
    assert len(j) == len(s) == len(ss)
    for col in ("is_eligible", "is_converted", "attributed_order_count"):
        assert (j[f"{col}_ref"] == j[f"{col}_sql"]).all(), col
    assert (
        j["resolved_customer_id_ref"]
        .astype("Int64")
        .equals(j["resolved_customer_id_sql"].astype("Int64"))
    )


def test_cohorts_match_reference(main_engine: Engine, core: dict[str, pd.DataFrame]) -> None:
    ref = kref.compute_cohorts(core, ref_params(main_engine))
    with main_engine.connect() as conn:
        sql = pd.read_sql(
            text(
                "SELECT cohort_size, is_fully_observed, active_customers FROM mart.agg_customer_cohorts "
                "ORDER BY cohort_month, months_since_first_order"
            ),
            conn,
        )
    assert ref["cohort_size"].tolist() == sql["cohort_size"].tolist()
    assert ref["is_fully_observed"].tolist() == sql["is_fully_observed"].tolist()
    assert [None if pd.isna(x) else int(x) for x in ref["active_customers"]] == [
        None if pd.isna(x) else int(x) for x in sql["active_customers"]
    ]


def test_risk_tiers_match_reference(main_engine: Engine, core: dict[str, pd.DataFrame]) -> None:
    """Every column of seller_risk_rule_tiers matches the independent reference."""
    from tests.integration.risk_helpers import risk_mismatches  # noqa: PLC0415

    problems, sql = risk_mismatches(main_engine, core, ref_params(main_engine))
    assert problems == []
    assert len(sql) > 0


def test_all_assertions_pass(main_engine: Engine) -> None:
    result = run_quality(main_engine)
    assert result.passed, [f"{r['family']}/{r['name']}" for r in result.failed]


def test_customer_analytics_match_reference(main_engine: Engine) -> None:
    from tests.integration.customer_helpers import customer_mismatches  # noqa: PLC0415

    problems, _ = customer_mismatches(main_engine)
    assert problems == []


def test_seller_risk_ml_features_and_labels_match_reference(main_engine: Engine) -> None:
    from tests.integration.ml_helpers import ml_mismatches  # noqa: PLC0415

    problems, sql = ml_mismatches(main_engine)
    assert problems == []
    assert len(sql["ml_seller_features"]) == len(sql["ml_seller_risk_labels"]) > 0
