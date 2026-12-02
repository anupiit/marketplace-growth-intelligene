"""Phase 7B: database-level enforcement of the agent allowlist, plus validator + executor end to end.

Runs against POSTGRES_TEST_DB on a generated small run (synthetic data). Raw SQL sent directly as
mgip_agent (bypassing the validator) proves that PostgreSQL privileges hold on their own.
"""

from __future__ import annotations

from pathlib import Path

import pytest
from sqlalchemy import Engine, text
from sqlalchemy.exc import DBAPIError

from mgip.agent.errors import AgentError, ErrorCode
from mgip.agent.sql.executor import execute_validated
from mgip.agent.sql.grants import apply_agent_grants
from mgip.agent.sql.guard import ValidatedSQL, validate_sql
from mgip.agent.sql.policy import Allowlist, load_allowlist, policy_from_database
from mgip.config.settings import get_settings
from mgip.db.sqlrun import assertion_violations
from mgip.exceptions import PipelineError
from mgip.pipeline.loader import load_run
from mgip.pipeline.transform import MART_ASSERTIONS_DIR, run_transform

pytestmark = pytest.mark.integration

AGENT = get_settings().mgip_agent_user
ASSERTION_26 = MART_ASSERTIONS_DIR / "26_agent_privileges.sql"
EXCLUDED = (
    "kpi_params", "ml_params", "customer_params", "customer_segment_rules", "ml_feature_sets",
    "ml_training_runs", "ml_model_versions", "ml_evaluation_metrics", "ml_predictions",
    "ml_seller_features", "ml_seller_risk_labels", "dim_customer", "agg_customer_asof",
    "agg_customer_profile", "bi_customer_profile", "customer_churn_labels",
    "fct_purchase_occasions", "fct_purchase_intervals", "bridge_order_occasion",
    "v_customer_rfm_current", "fct_sessions", "fct_reviews", "bi_sessions_daily",
)  # fmt: skip


@pytest.fixture(scope="module")
def mart(app_engine: Engine, validated_run: Path, workspace: dict[str, Path]) -> Engine:
    load_run(validated_run, app_engine, workspace["processed"])
    result = run_transform(app_engine, workspace["raw"])
    assert result.assertions["26_agent_privileges"] == 0
    return app_engine


def raw_denied(engine: Engine, sql: str) -> bool:
    """True when PostgreSQL refuses the statement (privilege / read-only), not a syntax error."""
    try:
        with engine.begin() as conn:
            conn.execute(text(sql))
    except DBAPIError as exc:
        msg = str(exc.orig).lower()
        return "permission denied" in msg or "read-only transaction" in msg or "must be" in msg
    return False


def violations_26(conn) -> int:
    return assertion_violations(conn, ASSERTION_26, "rows")


# ------------------------------------------------------------------ approved objects readable
def test_policy_from_database_matches_the_allowlist(mart: Engine, agent_engine: Engine) -> None:
    allow = load_allowlist()
    policy = policy_from_database(agent_engine, allow)
    assert set(policy.tables) == set(allow.objects)
    for name, cols in allow.column_objects().items():
        assert policy.tables[name] == frozenset(cols), name


def test_every_approved_object_is_readable_through_validator_and_executor(
    mart: Engine, agent_engine: Engine
) -> None:
    policy = policy_from_database(agent_engine)
    for name in sorted(policy.tables):
        q = validate_sql(f"SELECT * FROM {name} LIMIT 3", policy, max_rows=10)
        res = execute_validated(q, engine=agent_engine, max_rows=10)
        assert set(res.columns) == set(policy.tables[name]), name
        assert res.row_count <= 3


def test_agent_dataset_info_is_safe_and_marked_synthetic(
    mart: Engine, agent_engine: Engine
) -> None:
    with agent_engine.connect() as conn:
        row = conn.execute(text("SELECT * FROM mart.agent_dataset_info")).mappings().one()
    assert row["is_synthetic"] is True and "synthetic" in row["data_note"].lower()
    assert "dataset_fingerprint" not in row and "run_id" not in row


# ------------------------------------------------------------------ excluded objects / columns
@pytest.mark.parametrize("obj", EXCLUDED)
def test_excluded_mart_objects_are_denied_by_postgres(
    mart: Engine, agent_engine: Engine, obj: str
) -> None:
    with mart.connect() as conn:
        exists = conn.execute(text("SELECT to_regclass(:o)"), {"o": f"mart.{obj}"}).scalar_one()
    assert exists is not None, f"mart.{obj} should exist in the test mart"
    assert raw_denied(agent_engine, f"SELECT 1 FROM mart.{obj} LIMIT 1")


@pytest.mark.parametrize(
    "sql",
    [
        "SELECT customer_id FROM mart.fct_orders LIMIT 1",
        "SELECT session_id FROM mart.fct_orders LIMIT 1",
        "SELECT * FROM mart.fct_orders LIMIT 1",  # '*' needs every column
        "SELECT o FROM mart.fct_orders o LIMIT 1",  # whole-row reference
        "SELECT customer_id FROM mart.fct_order_items LIMIT 1",
        "SELECT customer_id FROM mart.fct_shipments LIMIT 1",
        "SELECT seller_tier FROM mart.dim_seller LIMIT 1",
        "SELECT training_run_id FROM mart.bi_ml_model_current LIMIT 1",
        "SELECT feature_set_id FROM mart.bi_ml_predictions LIMIT 1",
        "SELECT unit_cost FROM mart.dim_product LIMIT 1",
        "SELECT order_ts FROM mart.fct_orders LIMIT 1",
        "SELECT order_id FROM mart.fct_orders WHERE customer_id IS NOT NULL LIMIT 1",
    ],
)
def test_non_allowlisted_columns_are_denied_by_postgres(
    mart: Engine, agent_engine: Engine, sql: str
) -> None:
    with mart.connect() as conn:  # only meaningful where the column exists
        col = sql.split("SELECT ")[1].split(" ", maxsplit=1)[0]
        if col not in ("*", "o", "order_id"):
            table = sql.split("FROM mart.")[1].split(" ", maxsplit=1)[0]
            present = conn.execute(
                text(
                    "SELECT count(*) FROM information_schema.columns WHERE table_schema = 'mart' "
                    "AND table_name = :t AND column_name = :c"
                ),
                {"t": table, "c": col},
            ).scalar_one()
            if not present:
                pytest.skip(f"{table}.{col} does not exist")
    assert raw_denied(agent_engine, sql)


def test_allowlisted_fact_columns_and_counts_are_readable(
    mart: Engine, agent_engine: Engine
) -> None:
    with agent_engine.connect() as conn:
        assert conn.execute(text("SELECT count(*) FROM mart.fct_orders")).scalar_one() > 0
        conn.execute(text("SELECT order_id, nmv FROM mart.fct_orders LIMIT 1")).all()


@pytest.mark.parametrize(
    "sql",
    [
        "SELECT 1 FROM core.orders LIMIT 1",
        "SELECT 1 FROM core.customers LIMIT 1",
        "SELECT 1 FROM ops.pipeline_runs LIMIT 1",
        "SELECT 1 FROM ops.agent_grants LIMIT 1",
        "SELECT 1 FROM ops.schema_migrations LIMIT 1",
    ],
)
def test_core_and_ops_are_denied(mart: Engine, agent_engine: Engine, sql: str) -> None:
    assert raw_denied(agent_engine, sql)


# ------------------------------------------------------------------ no writes
@pytest.mark.parametrize(
    "sql",
    [
        # well-formed statements, so the privilege check (not a type error) is what fails
        "INSERT INTO mart.fct_orders SELECT * FROM mart.fct_orders LIMIT 0",
        "UPDATE mart.fct_orders SET nmv = nmv WHERE false",
        "DELETE FROM mart.dim_date",
        "TRUNCATE mart.agg_seller_monthly",
        "CREATE TABLE mart.agent_x (x int)",
        "CREATE TABLE public.agent_x (x int)",
        "CREATE TEMP TABLE agent_x (x int)",
        "CREATE VIEW mart.agent_v AS SELECT 1",
        "CREATE FUNCTION mart.agent_f() RETURNS int LANGUAGE sql AS 'SELECT 1'",
        "CREATE FUNCTION pg_temp.agent_f() RETURNS int LANGUAGE sql AS 'SELECT 1'",
        "SET TRANSACTION READ WRITE; CREATE TABLE public.agent_y (x int)",
        # read-only flag overridden: the missing privilege alone must still stop the write
        "SET TRANSACTION READ WRITE; DELETE FROM mart.dim_date WHERE false",
        "SET TRANSACTION READ WRITE; UPDATE mart.fct_orders SET nmv = nmv WHERE false",
        "SET TRANSACTION READ WRITE; TRUNCATE mart.agg_seller_monthly",
        "ALTER VIEW mart.v_kpi_summary RENAME TO x",
        "DROP VIEW mart.v_kpi_summary",
    ],
)
def test_agent_cannot_write_or_create_anything(
    mart: Engine, agent_engine: Engine, sql: str
) -> None:
    assert raw_denied(agent_engine, sql)


# ------------------------------------------------------------------ inherited privileges / bypass
def test_no_role_membership_public_grant_or_elevated_attribute(mart: Engine) -> None:
    with mart.connect() as conn:
        members = conn.execute(
            text(
                "SELECT m.roleid::regrole::text FROM pg_auth_members m "
                "JOIN pg_roles r ON r.oid = m.member WHERE r.rolname = :a"
            ),
            {"a": AGENT},
        ).all()
        attrs = conn.execute(
            text(
                "SELECT rolsuper, rolcreaterole, rolcreatedb, rolbypassrls, rolreplication "
                "FROM pg_roles WHERE rolname = :a"
            ),
            {"a": AGENT},
        ).one()
        public = conn.execute(
            text(
                "SELECT n.nspname, c.relname FROM pg_class c "
                "JOIN pg_namespace n ON n.oid = c.relnamespace, aclexplode(c.relacl) x "
                "WHERE n.nspname IN ('mart', 'core', 'ops') AND x.grantee = 0"
            )
        ).all()
        db_priv = conn.execute(
            text("SELECT has_database_privilege(:a, current_database(), 'CREATE, TEMPORARY')"),
            {"a": AGENT},
        ).scalar_one()
        default_acl = conn.execute(
            text(
                "SELECT count(*) FROM pg_default_acl d, aclexplode(d.defaclacl) x "
                "WHERE x.grantee = (SELECT oid FROM pg_roles WHERE rolname = :a)"
            ),
            {"a": AGENT},
        ).scalar_one()
    assert members == []
    assert not any(attrs)
    assert public == []
    assert db_priv is False
    assert default_acl == 0


@pytest.mark.parametrize(
    "sql",
    [
        "SET ROLE mgip_app",
        "SET ROLE mgip_bi",
        "SET SESSION AUTHORIZATION mgip_app",
    ],
)
def test_agent_cannot_assume_another_role(mart: Engine, agent_engine: Engine, sql: str) -> None:
    assert raw_denied(agent_engine, sql)


def test_allowlisted_views_expose_no_forbidden_columns(mart: Engine) -> None:
    """Views run with their owner's rights, so a whole-object grant on a view must not carry
    restricted columns. Checked on the live column list of every whole-object grant."""
    allow = load_allowlist()
    whole = [k for k, v in allow.objects.items() if v == "all"]
    with mart.connect() as conn:
        rows = conn.execute(
            text(
                "SELECT table_name, column_name FROM information_schema.columns "
                "WHERE table_schema = 'mart' AND table_name = ANY(:t) AND column_name = ANY(:f)"
            ),
            {"t": whole, "f": list(allow.forbidden_columns)},
        ).all()
    assert rows == []


def test_validator_blocks_catalog_reads_that_postgres_itself_allows(
    mart: Engine, agent_engine: Engine
) -> None:
    """System catalogs stay readable to every role (decision: do not revoke them); the
    validator is the control. pg_views would reveal view definitions."""
    with agent_engine.connect() as conn:
        assert conn.execute(text("SELECT count(*) FROM pg_catalog.pg_views")).scalar_one() > 0
    policy = policy_from_database(agent_engine)
    for sql in (
        "SELECT definition FROM pg_catalog.pg_views",
        "SELECT table_name FROM information_schema.tables",
        "SELECT current_setting('search_path')",
    ):
        with pytest.raises(AgentError):
            validate_sql(sql, policy, max_rows=10)


# ------------------------------------------------------------------ executor: second layer
def test_executor_maps_privilege_errors_when_the_validator_is_bypassed(
    mart: Engine, agent_engine: Engine
) -> None:
    forged = ValidatedSQL("SELECT run_id FROM mart.kpi_params", (), (), row_limit=11)
    with pytest.raises(AgentError) as info:
        execute_validated(forged, engine=agent_engine, max_rows=10)
    assert info.value.code is ErrorCode.E_DB_PERMISSION
    assert "kpi_params" not in info.value.user_message


def test_executor_never_writes_even_with_forged_sql(mart: Engine, agent_engine: Engine) -> None:
    with mart.connect() as conn:
        before = conn.execute(text("SELECT count(*) FROM mart.dim_date")).scalar_one()
    forged = ValidatedSQL("DELETE FROM mart.dim_date", (), (), row_limit=11)
    with pytest.raises(AgentError) as info:
        execute_validated(forged, engine=agent_engine, max_rows=10)
    assert info.value.code in (ErrorCode.E_DB_PERMISSION, ErrorCode.E_DB_OTHER)
    with mart.connect() as conn:
        assert conn.execute(text("SELECT count(*) FROM mart.dim_date")).scalar_one() == before


def test_row_limit_and_truncation(mart: Engine, agent_engine: Engine) -> None:
    policy = policy_from_database(agent_engine)
    q = validate_sql("SELECT order_id FROM fct_orders ORDER BY order_id", policy, max_rows=5)
    res = execute_validated(q, engine=agent_engine, max_rows=5)
    assert res.row_count == 5 and res.truncated is True
    q = validate_sql(
        "SELECT order_id FROM fct_orders ORDER BY order_id LIMIT 3", policy, max_rows=5
    )
    res = execute_validated(q, engine=agent_engine, max_rows=5)
    assert res.row_count == 3 and res.truncated is False


def test_server_side_fetch_is_bounded_even_without_a_sql_limit(
    mart: Engine, agent_engine: Engine
) -> None:
    forged = ValidatedSQL("SELECT order_id FROM mart.fct_orders", (), (), row_limit=6)
    res = execute_validated(forged, engine=agent_engine, max_rows=5)
    assert res.row_count == 5 and res.truncated is True


def test_result_size_limit(mart: Engine, agent_engine: Engine) -> None:
    policy = policy_from_database(agent_engine)
    q = validate_sql("SELECT * FROM fct_order_items", policy, max_rows=1000)
    with pytest.raises(AgentError) as info:
        execute_validated(q, engine=agent_engine, max_rows=1000, max_bytes=10_000)
    assert info.value.code is ErrorCode.E_RESULT_TOO_LARGE


def test_statement_timeout_is_enforced(mart: Engine, agent_engine: Engine) -> None:
    policy = policy_from_database(agent_engine)
    heavy = validate_sql(
        "SELECT count(*) AS n FROM fct_order_items a CROSS JOIN fct_order_items b "
        "CROSS JOIN fct_order_items c",
        policy,
        max_rows=10,
    )
    with pytest.raises(AgentError) as info:
        execute_validated(heavy, engine=agent_engine, max_rows=10, timeout_ms=300)
    assert info.value.code is ErrorCode.E_DB_TIMEOUT


def test_role_level_timeout_applies_to_raw_sessions(mart: Engine, agent_engine: Engine) -> None:
    with agent_engine.connect() as conn:
        assert conn.execute(text("SHOW statement_timeout")).scalar_one() not in ("0", "0ms")
        assert conn.execute(text("SHOW transaction_read_only")).scalar_one() == "on"
    with pytest.raises(DBAPIError) as info, agent_engine.begin() as conn:
        conn.execute(text("SET LOCAL statement_timeout = 200"))
        conn.execute(text("SELECT pg_sleep(2)"))
    assert "statement timeout" in str(info.value.orig).lower()


# ------------------------------------------------------------------ grant step and assertion 26
def test_assertion_26_detects_privilege_drift(mart: Engine) -> None:
    drifts = [
        f"GRANT SELECT ON mart.kpi_params TO {AGENT}",
        f"GRANT SELECT (customer_id) ON mart.fct_orders TO {AGENT}",
        f"GRANT INSERT ON mart.dim_date TO {AGENT}",
        "GRANT SELECT ON mart.dim_date TO PUBLIC",
        f"ALTER DEFAULT PRIVILEGES IN SCHEMA mart GRANT SELECT ON TABLES TO {AGENT}",
        f"REVOKE SELECT ON mart.v_kpi_summary FROM {AGENT}",
    ]
    for ddl in drifts:
        with mart.connect() as conn:
            trans = conn.begin()
            try:
                assert violations_26(conn) == 0
                conn.exec_driver_sql(ddl)
                assert violations_26(conn) > 0, ddl
            finally:
                trans.rollback()


def test_grant_step_fails_closed_and_leaves_privileges_untouched(
    mart: Engine, agent_engine: Engine
) -> None:
    good = load_allowlist()
    bad_objects = dict(good.objects) | {"no_such_view": "all"}
    bad = Allowlist.model_validate(good.model_dump(by_alias=True) | {"objects": bad_objects})
    leaky = Allowlist.model_validate(
        good.model_dump(by_alias=True) | {"objects": dict(good.objects) | {"fct_sessions": "all"}}
    )
    for allow in (bad, leaky):
        with mart.connect() as conn:
            trans = conn.begin()
            try:
                with pytest.raises(PipelineError):
                    apply_agent_grants(conn, AGENT, allow)
            finally:
                trans.rollback()
    with agent_engine.connect() as conn:
        conn.execute(text("SELECT count(*) FROM mart.v_kpi_summary")).scalar_one()
    with mart.connect() as conn:
        assert violations_26(conn) == 0


def test_grants_are_restored_by_every_transform(
    mart: Engine, agent_engine: Engine, workspace: dict[str, Path]
) -> None:
    with mart.connect() as conn:
        before = conn.execute(
            text("SELECT count(*) FROM ops.agent_grants WHERE grantee = :a"), {"a": AGENT}
        ).scalar_one()
    result = run_transform(mart, workspace["raw"])  # drops and recreates every mart object
    assert result.assertions["26_agent_privileges"] == 0
    with mart.connect() as conn:
        after = conn.execute(
            text("SELECT count(*) FROM ops.agent_grants WHERE grantee = :a"), {"a": AGENT}
        ).scalar_one()
    assert before == after > 0
    with agent_engine.connect() as conn:
        assert conn.execute(text("SELECT count(*) FROM mart.v_kpi_summary")).scalar_one() == 17
    assert raw_denied(agent_engine, "SELECT 1 FROM mart.kpi_params")


# ------------------------------------------------------------------ mgip_bi unaffected
def test_bi_still_reads_every_mart_relation_in_full(mart: Engine, bi_engine: Engine) -> None:
    with mart.connect() as conn:
        rels = (
            conn.execute(
                text(
                    "SELECT c.relname FROM pg_class c JOIN pg_namespace n ON n.oid = c.relnamespace "
                    "WHERE n.nspname = 'mart' AND c.relkind IN ('r', 'v') ORDER BY 1"
                )
            )
            .scalars()
            .all()
        )
        partial = conn.execute(
            text(
                "SELECT c.relname, a.attname FROM pg_class c "
                "JOIN pg_namespace n ON n.oid = c.relnamespace "
                "JOIN pg_attribute a ON a.attrelid = c.oid AND a.attnum > 0 AND NOT a.attisdropped "
                "WHERE n.nspname = 'mart' AND c.relkind IN ('r', 'v') "
                "AND NOT has_column_privilege('mgip_bi', c.oid, a.attname, 'SELECT')"
            )
        ).all()
        acl = conn.execute(
            text(
                "SELECT defaclacl::text FROM pg_default_acl "
                "WHERE defaclnamespace = 'mart'::regnamespace AND defaclobjtype = 'r'"
            )
        ).scalar_one()
    assert partial == []
    assert "mgip_bi=r/" in acl and f"{AGENT}=" not in acl
    with bi_engine.connect() as conn:
        for rel in rels:
            conn.execute(text(f'SELECT * FROM mart."{rel}" LIMIT 1')).all()
    assert raw_denied(bi_engine, "DELETE FROM mart.dim_date")
    assert raw_denied(bi_engine, "SELECT 1 FROM core.orders LIMIT 1")
