"""Allowlist policy and executor safety checks that need no database."""

from __future__ import annotations

from pathlib import Path

import pytest
from psycopg import errors as pg_errors
from sqlalchemy import create_engine

from mgip.agent.errors import AgentError, ErrorCode
from mgip.agent.sql.executor import _map_error, execute_validated
from mgip.agent.sql.guard import ValidatedSQL
from mgip.agent.sql.policy import load_allowlist, policy_from_columns
from mgip.exceptions import ConfigError

# Objects the approved decisions exclude from the agent (2026-11-23)
EXCLUDED = {
    "kpi_params", "ml_params", "customer_params", "customer_segment_rules",
    "ml_feature_sets", "ml_training_runs", "ml_model_versions", "ml_evaluation_metrics",
    "ml_predictions", "ml_seller_features", "ml_seller_risk_labels",
    "dim_customer", "agg_customer_asof", "agg_customer_profile", "bi_customer_profile",
    "customer_churn_labels", "fct_purchase_occasions", "fct_purchase_intervals",
    "bridge_order_occasion", "v_customer_rfm_current", "fct_sessions", "fct_reviews",
    "bi_sessions_daily",
}  # fmt: skip
FACTS = ("fct_orders", "fct_order_items", "fct_shipments", "fct_returns")


def test_real_allowlist_loads_and_respects_the_approved_decisions() -> None:
    allow = load_allowlist()
    assert allow.schema_ == "mart"
    assert not EXCLUDED & set(allow.objects), "an excluded object is allowlisted"
    for fact in FACTS:  # decision 4: explicit column-level grants on fact tables
        assert isinstance(allow.objects[fact], tuple), f"{fact} must be column-scoped"
    forbidden = set(allow.forbidden_columns)
    assert {"customer_id", "session_id", "artifact_path", "dataset_fingerprint"} <= forbidden
    for name, cols in allow.column_objects().items():
        assert not set(cols) & forbidden, name
    assert allow.limits.max_joins == 8 and allow.limits.max_nesting_depth == 6


def _write(tmp_path: Path, body: str) -> Path:
    p = tmp_path / "allow.yaml"
    p.write_text(body, encoding="utf-8")
    return p


BASE = """version: 1
schema: mart
limits: {max_joins: 8, max_nesting_depth: 6, max_string_literal_chars: 256, max_sql_chars: 20000}
forbidden_columns: [customer_id]
"""


@pytest.mark.parametrize(
    "objects",
    [
        "objects: {fct_orders: [order_id, customer_id]}",  # forbidden column granted
        "objects: {fct_orders: [order_id, order_id]}",  # duplicate
        "objects: {fct_orders: []}",  # empty column list
        'objects: {"fct orders; drop": all}',  # not an identifier
        "objects: {fct_orders: [Order_Id]}",  # not a lower-case identifier
        "objects: {fct_orders: some}",  # neither 'all' nor a list
    ],
)
def test_invalid_allowlists_fail_closed(tmp_path: Path, objects: str) -> None:
    with pytest.raises(ConfigError):
        load_allowlist(_write(tmp_path, BASE + objects + "\n"))


def test_schema_other_than_mart_is_refused(tmp_path: Path) -> None:
    body = BASE.replace("schema: mart", "schema: core") + "objects: {orders: all}\n"
    with pytest.raises(ConfigError):
        load_allowlist(_write(tmp_path, body))


def test_policy_fails_closed_when_an_allowlisted_object_is_not_visible(tmp_path: Path) -> None:
    allow = load_allowlist(
        _write(tmp_path, BASE + "objects: {fct_orders: [order_id, nmv], v_x: all}\n")
    )
    with pytest.raises(ConfigError):
        policy_from_columns(allow, {"fct_orders": {"order_id", "nmv"}})  # v_x missing
    with pytest.raises(ConfigError):
        policy_from_columns(allow, {"fct_orders": {"order_id"}, "v_x": {"a"}})  # nmv not granted
    policy = policy_from_columns(
        allow, {"fct_orders": {"order_id", "nmv"}, "v_x": {"a", "customer_id"}}
    )
    assert policy.tables["fct_orders"] == frozenset({"order_id", "nmv"})
    assert policy.tables["v_x"] == frozenset({"a"}), "forbidden names never enter the policy"


def _validated() -> ValidatedSQL:
    return ValidatedSQL(sql="SELECT 1", tables=(), columns=(), row_limit=11)


def test_executor_refuses_raw_strings() -> None:
    with pytest.raises(AgentError) as info:
        execute_validated("SELECT 1")  # type: ignore[arg-type]
    assert info.value.code is ErrorCode.E_SECURITY


@pytest.mark.parametrize("user", ["mgip_app", "mgip_bi", "postgres"])
def test_executor_refuses_non_agent_credentials(user: str) -> None:
    engine = create_engine(f"postgresql+psycopg://{user}:x@127.0.0.1:1/none")
    with pytest.raises(AgentError) as info:
        execute_validated(_validated(), engine=engine, max_rows=10)
    assert info.value.code is ErrorCode.E_SECURITY


def test_executor_refuses_a_validated_limit_above_its_own() -> None:
    with pytest.raises(AgentError) as info:
        execute_validated(_validated(), max_rows=5)  # row_limit 11 > 5 + 1
    assert info.value.code is ErrorCode.E_SECURITY


@pytest.mark.parametrize(
    ("exc", "code"),
    [
        (
            pg_errors.QueryCanceled("canceling statement due to statement timeout"),
            ErrorCode.E_DB_TIMEOUT,
        ),
        (
            pg_errors.InsufficientPrivilege("permission denied for table kpi_params"),
            ErrorCode.E_DB_PERMISSION,
        ),
        (pg_errors.ReadOnlySqlTransaction("cannot execute INSERT"), ErrorCode.E_DB_PERMISSION),
        (pg_errors.UndefinedColumn("column x does not exist"), ErrorCode.E_DB_OTHER),
    ],
)
def test_database_errors_map_to_stable_codes(exc: Exception, code: ErrorCode) -> None:
    err = _map_error(exc)
    assert err.code is code
    assert "permission denied" not in err.user_message and "kpi_params" not in err.user_message


def test_error_detail_is_sanitized() -> None:
    err = _map_error(
        pg_errors.UndefinedTable("postgresql://mgip_agent:s3cret@localhost/db password=s3cret")
    )
    assert "s3cret" not in err.detail and "s3cret" not in err.user_message
