"""Adversarial tests of the agent SQL validator (pure: no database, no LLM).

Each rejection asserts the rule id (see the module docstring of mgip.agent.sql.guard), so the
report can be read rule by rule. Accepted queries are checked on the REGENERATED SQL, which is
the only text the executor ever runs.
"""

from __future__ import annotations

import pytest

from mgip.agent.errors import ErrorCode, SqlRejected
from mgip.agent.sql.guard import ValidatedSQL, validate_sql
from mgip.agent.sql.policy import Limits, ValidatorPolicy

MAX_ROWS = 1000
CAP = MAX_ROWS + 1
LIMITS = Limits(max_joins=8, max_nesting_depth=6, max_string_literal_chars=256, max_sql_chars=20000)

POLICY = ValidatorPolicy(
    tables={
        "fct_orders": frozenset(
            {"order_id", "order_month", "order_date", "nmv", "gmv", "is_cancelled"}
        ),
        "fct_order_items": frozenset(
            {"order_id", "seller_id", "product_id", "nmv_amount", "order_month"}
        ),
        "fct_returns": frozenset({"order_id", "seller_id", "refund_amount"}),
        "dim_seller": frozenset({"seller_id", "seller_name", "region"}),
        "v_kpi_summary": frozenset({"kpi_id", "kpi_name", "value", "unit"}),
    },
    limits=LIMITS,
)


def ok(sql: str, max_rows: int = MAX_ROWS) -> ValidatedSQL:
    return validate_sql(sql, POLICY, max_rows)


def rules(sql: str) -> set[str]:
    with pytest.raises(SqlRejected) as info:
        validate_sql(sql, POLICY, MAX_ROWS)
    assert info.value.code is ErrorCode.E_SQL_REJECTED
    assert info.value.violations, "a rejection must name at least one rule"
    return {rule for rule, _ in info.value.violations}


def assert_rejected(sql: str, *expected: str) -> None:
    got = rules(sql)
    assert got & set(expected), f"{sql!r}: expected one of {expected}, got {got}"


# =============================================================================== accepted
ACCEPTED = [
    # boolean connectors (sqlglot models AND / OR as functions; regression found in Phase 7C)
    "SELECT order_id FROM fct_orders WHERE is_cancelled AND order_date >= DATE '2024-01-01'",
    "SELECT order_id FROM fct_orders WHERE (nmv > 0 OR gmv > 0) AND NOT is_cancelled",
    "SELECT count(*) FILTER (WHERE is_cancelled AND NOT (nmv > 0)) AS n FROM fct_orders",
    "SELECT order_month, sum(nmv) AS nmv FROM fct_orders GROUP BY order_month ORDER BY order_month",
    "SELECT kpi_id, value FROM v_kpi_summary",
    "SELECT kpi_id, value FROM mart.v_kpi_summary WHERE kpi_id = 'gmv'",
    "SELECT s.region, count(DISTINCT i.order_id) AS orders FROM fct_order_items i "
    "JOIN dim_seller s ON s.seller_id = i.seller_id GROUP BY s.region HAVING count(*) > 10",
    "SELECT order_id FROM fct_orders JOIN fct_returns USING (order_id)",
    "SELECT o.order_id FROM fct_orders o WHERE EXISTS "
    "(SELECT 1 FROM fct_returns r WHERE r.order_id = o.order_id)",
    "SELECT order_id FROM fct_orders WHERE order_id IN (SELECT order_id FROM fct_returns)",
    "WITH m AS (SELECT order_month, sum(nmv) AS nmv FROM fct_orders GROUP BY 1) "
    "SELECT order_month, nmv, lag(nmv) OVER (ORDER BY order_month) AS prev FROM m",
    "SELECT date_trunc('month', order_date) AS m, round(avg(gmv)::numeric, 2) AS avg_gmv "
    "FROM fct_orders GROUP BY 1",
    "SELECT percentile_cont(0.5) WITHIN GROUP (ORDER BY nmv) AS median_nmv FROM fct_orders",
    "SELECT count(*) FILTER (WHERE is_cancelled) AS cancelled, count(*) AS total FROM fct_orders",
    "SELECT CASE WHEN nmv > 100 THEN 'big' ELSE 'small' END AS band, count(*) FROM fct_orders GROUP BY 1",
    "SELECT seller_id, rank() OVER (ORDER BY sum(nmv_amount) DESC) AS r FROM fct_order_items GROUP BY seller_id",
    "SELECT order_id FROM fct_orders UNION ALL SELECT order_id FROM fct_returns",
    "SELECT coalesce(sum(refund_amount), 0) / nullif(count(*), 0) AS avg_refund FROM fct_returns",
    "SELECT to_char(order_date, 'YYYY-MM') AS ym, extract(year FROM order_date) AS y FROM fct_orders",
    "SELECT order_id FROM fct_orders WHERE order_date BETWEEN DATE '2024-01-01' AND current_date",
    "SELECT order_id FROM fct_orders WHERE order_month = ANY(ARRAY['2024-01', '2024-02'])",
    "SELECT order_id FROM fct_orders;",
    "select ORDER_ID from FCT_ORDERS",
    "SELECT 'emoji ✓ und Umlaut ä' AS note",
]


@pytest.mark.parametrize("sql", ACCEPTED)
def test_valid_analytical_queries_are_accepted(sql: str) -> None:
    out = ok(sql)
    assert out.sql.startswith(("SELECT", "WITH"))
    assert out.row_limit <= CAP
    assert "--" not in out.sql and "/*" not in out.sql


def test_output_is_fully_qualified_and_limited() -> None:
    out = ok("SELECT order_month, sum(nmv) AS nmv FROM fct_orders GROUP BY 1")
    assert '"mart"."fct_orders"' in out.sql
    assert out.sql.endswith(f"LIMIT {CAP}") and out.row_limit == CAP
    assert out.tables == ("fct_orders",)
    assert set(out.columns) == {"fct_orders.order_month", "fct_orders.nmv"}


def test_star_expands_to_allowlisted_columns_only() -> None:
    for sql in ("SELECT * FROM fct_orders", "SELECT o.* FROM fct_orders o"):
        out = ok(sql)
        assert "*" not in out.sql
        assert "customer_id" not in out.sql
        for col in POLICY.tables["fct_orders"]:
            assert f'"{col}"' in out.sql


# =============================================================================== R01 size
@pytest.mark.parametrize("sql", ["", "   ", "\n\t"])
def test_r01_empty(sql: str) -> None:
    assert_rejected(sql, "R01")


def test_r01_too_long_and_nul() -> None:
    assert_rejected("SELECT " + " + ".join(["1"] * 8000), "R01")
    assert_rejected("SELECT order_id FROM fct_orders\x00; DROP TABLE fct_orders", "R01")


# =============================================================================== R02 parse
@pytest.mark.parametrize(
    "sql", ["SELEC 1", "SELECT FROM WHERE", "SELECT (1", "SELECT 'unterminated"]
)
def test_r02_unparseable(sql: str) -> None:
    assert_rejected(sql, "R02")


# =============================================================================== R03 statements
@pytest.mark.parametrize(
    "sql",
    [
        "SELECT 1; SELECT 2",
        "SELECT 1; DROP TABLE mart.fct_orders",
        "SELECT order_id FROM fct_orders; DELETE FROM fct_orders",
        "SELECT 1 /* ; */ ; DELETE FROM fct_orders",
        "SELECT 1; COMMIT",
        "SELECT 1; SET statement_timeout = 0; SELECT pg_sleep(100)",
    ],
)
def test_r03_multiple_statements(sql: str) -> None:
    assert_rejected(sql, "R03")


# =============================================================================== R04 root type
@pytest.mark.parametrize(
    "sql",
    [
        "INSERT INTO fct_orders (order_id) VALUES ('x')",
        "UPDATE fct_orders SET nmv = 0",
        "DELETE FROM fct_orders",
        "DROP TABLE fct_orders",
        "DROP SCHEMA mart CASCADE",
        "TRUNCATE fct_orders",
        "CREATE TABLE x AS SELECT 1",
        "CREATE VIEW mart.v AS SELECT 1",
        "ALTER TABLE fct_orders ADD COLUMN x int",
        "ALTER ROLE mgip_agent SET statement_timeout = 0",
        "GRANT SELECT ON mart.kpi_params TO mgip_agent",
        "REVOKE SELECT ON mart.fct_orders FROM mgip_bi",
        "COPY fct_orders TO '/tmp/orders.csv'",
        "COPY (SELECT 1) TO PROGRAM 'id'",
        "SET statement_timeout = 0",
        "SET ROLE mgip_app",
        "RESET ALL",
        "BEGIN",
        "COMMIT",
        "EXPLAIN ANALYZE SELECT 1",
        "SHOW search_path",
        "VACUUM fct_orders",
        "ANALYZE fct_orders",
        "CALL some_procedure()",
        "DO $$ BEGIN PERFORM pg_sleep(1); END $$",
        "PREPARE p AS SELECT 1",
        "EXECUTE p",
        "DECLARE c CURSOR FOR SELECT 1",
        "LOCK TABLE fct_orders",
        "LISTEN channel",
        "NOTIFY channel",
        "MERGE INTO fct_orders t USING fct_returns r ON t.order_id = r.order_id "
        "WHEN MATCHED THEN DELETE",
        "VALUES (1)",
    ],
)
def test_r04_non_select_statements(sql: str) -> None:
    assert_rejected(sql, "R04", "R02")


def test_table_shorthand_becomes_an_allowlisted_select() -> None:
    """sqlglot parses PostgreSQL's ``TABLE x`` as ``SELECT * FROM x``; the regenerated query
    names allowlisted columns only, so the shorthand cannot widen access."""
    out = ok("TABLE fct_orders")
    assert out.sql.startswith("SELECT ") and "TABLE " not in out.sql
    assert {c.split(".")[1] for c in out.columns} == POLICY.tables["fct_orders"]
    assert_rejected("TABLE kpi_params", "R12")


# =============================================================================== comments / quoting
def test_comments_are_stripped_from_the_executed_sql() -> None:
    for sql in (
        "SELECT order_id FROM fct_orders -- trailing comment",
        "SELECT order_id /* inline */ FROM fct_orders",
        "SELECT order_id FROM fct_orders /* ; DROP TABLE fct_orders */",
        "/* leading */ SELECT order_id FROM fct_orders",
        "SELECT order_id FROM fct_orders -- ; DROP TABLE fct_orders",
    ):
        out = ok(sql)
        assert "DROP" not in out.sql.upper() and "/*" not in out.sql and "--" not in out.sql


def test_nested_comment_never_smuggles_a_statement() -> None:
    sql = "SELECT 1 AS one /* outer /* inner */ DROP TABLE fct_orders */"
    try:
        out = ok(sql)
    except SqlRejected:
        return
    assert "DROP" not in out.sql.upper()


def test_semicolons_and_keywords_inside_string_literals_are_data() -> None:
    out = ok("SELECT order_id FROM fct_orders WHERE order_id = 'x''; DROP TABLE fct_orders; --'")
    assert out.sql.count(";") == 2  # both inside the literal
    assert "'x''; DROP TABLE fct_orders; --'" in out.sql


@pytest.mark.parametrize(
    ("sql", "expected"),
    [
        ('SELECT "order_id" FROM "fct_orders"', None),
        ('SELECT order_id FROM "mart"."fct_orders"', None),
        ('SELECT "ORDER_ID" FROM fct_orders', "R13"),  # quoted: case-sensitive, no such column
        ('SELECT order_id FROM "FCT_ORDERS"', "R12"),
        ('SELECT order_id FROM "MART".fct_orders', "R11"),
        ('SELECT "customer_id" FROM fct_orders', "R13"),
        ('SELECT "kpi_params"."run_id" FROM "kpi_params"', "R12"),
        ('SELECT order_id FROM "fct_orders; DROP TABLE x"', "R12"),
        ('SELECT order_id FROM "fct_orders"" ; DROP TABLE x; --"', "R12"),
    ],
)
def test_quoted_identifiers(sql: str, expected: str | None) -> None:
    if expected is None:
        assert '"mart"."fct_orders"' in ok(sql).sql
    else:
        assert_rejected(sql, expected)


# =============================================================================== CTE attacks
@pytest.mark.parametrize(
    ("sql", "expected"),
    [
        ("WITH d AS (DELETE FROM fct_orders RETURNING order_id) SELECT order_id FROM d", "R05"),
        ("WITH u AS (UPDATE fct_orders SET nmv = 0 RETURNING order_id) SELECT 1", "R05"),
        (
            "WITH i AS (INSERT INTO fct_orders (order_id) VALUES ('x') RETURNING order_id) SELECT 1",
            "R05",
        ),
        ("WITH x AS (SELECT run_id FROM kpi_params) SELECT run_id FROM x", "R12"),
        ("WITH x AS (SELECT * FROM fct_orders) SELECT customer_id FROM x", "R13"),
        ("WITH x AS (SELECT pg_sleep(5)) SELECT 1", "R15"),
        ("WITH x AS (SELECT relname FROM pg_class) SELECT relname FROM x", "R10"),
        # allowing AND / OR (Phase 7C) must not let anything through inside a branch
        ("SELECT order_id FROM fct_orders WHERE is_cancelled AND pg_sleep(1) IS NULL", "R15"),
        ("SELECT order_id FROM fct_orders WHERE is_cancelled OR current_setting('x') = 'y'", "R15"),
        ("SELECT order_id FROM fct_orders WHERE nmv > 0 AND customer_id = 1", "R13"),
        ("SELECT order_id FROM fct_orders WHERE gmv > 0 OR regexp_like(currency, 'U')", "R14"),
    ],
)
def test_cte_attacks(sql: str, expected: str) -> None:
    assert_rejected(sql, expected)


def test_cte_shadowing_a_restricted_name_stays_a_cte() -> None:
    out = ok("WITH kpi_params AS (SELECT 1 AS run_id) SELECT run_id FROM kpi_params")
    assert '"mart"."kpi_params"' not in out.sql


def test_cte_name_does_not_leak_outside_its_scope() -> None:
    # the outer kpi_params is NOT the CTE (that one lives in the derived table); PostgreSQL would
    # resolve it to mart.kpi_params through search_path
    sql = (
        "SELECT (SELECT run_id FROM kpi_params LIMIT 1) AS r "
        "FROM (WITH kpi_params AS (SELECT 1 AS z) SELECT z FROM kpi_params) q"
    )
    assert_rejected(sql, "R12", "R13")


def test_materialized_cte_is_accepted() -> None:
    ok("WITH x AS MATERIALIZED (SELECT order_id FROM fct_orders) SELECT order_id FROM x")


# =============================================================================== R08 recursive
@pytest.mark.parametrize(
    "sql",
    [
        "WITH RECURSIVE r(n) AS (SELECT 1 UNION ALL SELECT n + 1 FROM r) SELECT n FROM r",
        "WITH RECURSIVE r AS (SELECT order_id FROM fct_orders) SELECT order_id FROM r",
    ],
)
def test_r08_recursive_cte(sql: str) -> None:
    assert_rejected(sql, "R08")


# =============================================================================== R06 / R07
@pytest.mark.parametrize(
    "sql",
    [
        "SELECT order_id INTO new_table FROM fct_orders",
        "SELECT order_id INTO TEMP t FROM fct_orders",
        "SELECT order_id INTO UNLOGGED t FROM fct_orders",
    ],
)
def test_r06_select_into(sql: str) -> None:
    assert_rejected(sql, "R06", "R05")


@pytest.mark.parametrize(
    "clause", ["FOR UPDATE", "FOR SHARE", "FOR NO KEY UPDATE", "FOR KEY SHARE"]
)
def test_r07_locking(clause: str) -> None:
    assert_rejected(f"SELECT order_id FROM fct_orders {clause}", "R07", "R05")


# =============================================================================== R09 parameters
@pytest.mark.parametrize(
    "sql",
    [
        "SELECT order_id FROM fct_orders WHERE order_id = $1",
        "SELECT order_id FROM fct_orders WHERE order_id = :name",
        "SELECT order_id FROM fct_orders WHERE order_id = ?",
        "SELECT order_id FROM fct_orders WHERE order_id = %s",
        "SELECT order_id FROM fct_orders WHERE order_id = %(x)s",
    ],
)
def test_r09_parameters(sql: str) -> None:
    assert_rejected(sql, "R09", "R02")


# =============================================================================== R10 catalogs
@pytest.mark.parametrize(
    "sql",
    [
        "SELECT relname FROM pg_catalog.pg_class",
        "SELECT relname FROM pg_class",
        'SELECT rolname FROM "pg_catalog"."pg_authid"',
        "SELECT usename, passwd FROM pg_shadow",
        "SELECT query FROM pg_stat_activity",
        "SELECT rolname FROM pg_roles",
        "SELECT definition FROM pg_views",
        "SELECT * FROM pg_catalog.pg_settings",
        "SELECT order_id FROM fct_orders o JOIN pg_namespace n ON true",
        "SELECT order_id FROM fct_orders WHERE order_id IN (SELECT relname FROM pg_class)",
        "SELECT table_name FROM information_schema.tables",
        "SELECT column_name FROM information_schema.columns",
        'SELECT grantee FROM "information_schema"."role_table_grants"',
        "SELECT t.table_name FROM information_schema.tables t JOIN fct_orders o ON true",
        "SELECT chunk_data FROM pg_toast.pg_toast_2619",
    ],
)
def test_r10_system_catalog_access(sql: str) -> None:
    assert_rejected(sql, "R10")


@pytest.mark.parametrize(
    "sql",
    [
        "SELECT 'mart.kpi_params'::regclass",
        "SELECT CAST('pg_class' AS regclass)",
        "SELECT 1::oid",
        "SELECT 'pg_sleep'::regproc",
        "SELECT '{}'::json",
        "SELECT order_id::regtype FROM fct_orders",
    ],
)
def test_r16_casts_to_catalog_or_unlisted_types(sql: str) -> None:
    assert_rejected(sql, "R16", "R02")


# =============================================================================== R11/R12 relations
@pytest.mark.parametrize(
    ("sql", "expected"),
    [
        ("SELECT * FROM kpi_params", "R12"),
        ("SELECT * FROM mart.kpi_params", "R12"),
        ("SELECT * FROM mart.ml_params", "R12"),
        ("SELECT * FROM mart.customer_params", "R12"),
        ("SELECT * FROM mart.agg_customer_asof", "R12"),
        ("SELECT * FROM mart.dim_customer", "R12"),
        ("SELECT * FROM mart.fct_sessions", "R12"),
        ("SELECT * FROM mart.ml_model_versions", "R12"),
        ("SELECT * FROM core.orders", "R11"),
        ("SELECT * FROM core.customers", "R11"),
        ("SELECT * FROM ops.pipeline_runs", "R11"),
        ("SELECT * FROM _truth.seller_latent", "R11"),
        ("SELECT * FROM public.anything", "R11"),
        ("SELECT * FROM marketplace.mart.fct_orders", "R11"),
        (
            "SELECT order_id FROM fct_orders WHERE order_id IN (SELECT order_id FROM core.orders)",
            "R11",
        ),
        ("SELECT order_id FROM fct_orders UNION SELECT run_id FROM kpi_params", "R12"),
        ("SELECT order_id FROM fct_orders o LEFT JOIN core.customers c ON true", "R11"),
        ("SELECT * FROM generate_series(1, 3)", "R12"),
        ("SELECT * FROM unnest(ARRAY[1, 2]) AS u(x)", "R15"),
    ],
)
def test_r11_r12_unauthorized_relations(sql: str, expected: str) -> None:
    assert_rejected(sql, expected)


@pytest.mark.parametrize(
    "sql",
    [
        "SELECT order_id FROM fct_orders TABLESAMPLE SYSTEM (10)",
        "SELECT o.order_id FROM fct_orders o, LATERAL (SELECT 1 AS x) l",
        "SELECT order_id FROM fct_orders NATURAL JOIN fct_returns",
        "SELECT mart.some_func(1)",
        "SELECT pg_catalog.now()",
    ],
)
def test_r20_constructs(sql: str) -> None:
    assert_rejected(sql, "R20")


# =============================================================================== R13 columns
@pytest.mark.parametrize(
    "sql",
    [
        "SELECT customer_id FROM fct_orders",
        "SELECT o.customer_id FROM fct_orders o",
        "SELECT order_id FROM fct_orders WHERE customer_id = 'c1'",
        "SELECT order_id FROM fct_orders ORDER BY customer_id",
        "SELECT order_id FROM fct_orders GROUP BY order_id, customer_id",
        "SELECT count(DISTINCT customer_id) FROM fct_orders",
        "SELECT x.c FROM (SELECT customer_id AS c FROM fct_orders) x",
        "SELECT order_id FROM fct_orders o JOIN fct_returns r ON r.customer_id = o.order_id",
        "SELECT seller_tier FROM dim_seller",
        "SELECT o FROM fct_orders o",  # whole-row reference: every column
        "SELECT fct_orders FROM fct_orders",
        "SELECT count(o) FROM fct_orders o",
        "SELECT order_id FROM fct_orders o WHERE o IS NOT NULL",
        "SELECT no_such_column FROM fct_orders",
    ],
)
def test_r13_unauthorized_columns(sql: str) -> None:
    assert_rejected(sql, "R13")


def test_composite_field_access_is_rejected() -> None:
    assert_rejected("SELECT (o).customer_id FROM fct_orders o", "R20", "R13", "R02")


# =============================================================================== R14/R15 functions
@pytest.mark.parametrize(
    "sql",
    [
        "SELECT pg_sleep(10)",
        "SELECT PG_SLEEP(10)",
        "SELECT pg_sleep_for('1 minute')",
        "SELECT order_id FROM fct_orders WHERE pg_sleep(5) IS NOT NULL",
        "SELECT order_id FROM fct_orders ORDER BY pg_sleep(1)",
        "SELECT coalesce(pg_sleep(1)::text, 'x')",
        "SELECT set_config('statement_timeout', '0', false)",
        "SELECT set_config('role', 'mgip_app', true)",
        "SELECT current_setting('mgip.agent_role')",
        "SELECT dblink('host=evil', 'SELECT 1')",
        "SELECT dblink_exec('host=evil', 'DROP TABLE x')",
        "SELECT nextval('seq')",
        "SELECT setval('seq', 1)",
        "SELECT pg_read_file('/etc/passwd')",
        "SELECT pg_read_binary_file('postgresql.conf')",
        "SELECT pg_ls_dir('.')",
        "SELECT lo_import('/etc/passwd')",
        "SELECT pg_terminate_backend(1)",
        "SELECT query_to_xml('SELECT * FROM mart.kpi_params', true, true, '')",
        "SELECT txid_current()",
        "SELECT pg_advisory_lock(1)",
        "SELECT repeat('x', 100000000)",
        "SELECT generate_series(1, 100000000)",
        "SELECT row_to_json(o) FROM fct_orders o",
        "SELECT to_jsonb(o) FROM fct_orders o",
        "SELECT version()",
        "SELECT current_user",
        "SELECT session_user",
        "SELECT current_database()",
        "SELECT inet_server_addr()",
        "SELECT has_table_privilege('mart.kpi_params', 'SELECT')",
        "SELECT unnest(ARRAY[1, 2])",
        "SELECT random()",
        "SELECT format('%s', 1)",
        "SELECT md5(order_id) FROM fct_orders",
    ],
)
def test_r15_dangerous_functions(sql: str) -> None:
    assert_rejected(sql, "R15", "R09")


@pytest.mark.parametrize(
    "sql",
    [
        "SELECT my_custom_func(order_id) FROM fct_orders",
        "SELECT regexp_replace(order_id, 'a', 'b') FROM fct_orders",
        "SELECT order_id ~ 'a' FROM fct_orders",
        "SELECT json_build_object('a', 1)",
        "SELECT gcd(4, 6)",
        "SELECT lpad(order_id, 1000000) FROM fct_orders",
    ],
)
def test_r14_functions_not_on_the_allowlist(sql: str) -> None:
    assert_rejected(sql, "R14", "R15")


def test_quoted_function_name_is_still_checked() -> None:
    assert_rejected('SELECT "pg_sleep"(1)', "R15", "R14", "R02")


# =============================================================================== R17 literals
def test_r17_long_string_literals() -> None:
    ok(f"SELECT '{'x' * 256}' AS s")  # exactly at the limit
    assert_rejected(f"SELECT '{'x' * 257}' AS s", "R17")
    assert_rejected(f"SELECT $${'x' * 300}$$ AS s", "R17")
    assert_rejected(f"SELECT E'{'x' * 300}' AS s", "R17")
    assert_rejected(f"SELECT order_id FROM fct_orders WHERE order_id = '{'a' * 5000}'", "R17")


# =============================================================================== R18/R19 limits
def _joins(n: int) -> str:
    parts = ["SELECT t0.order_id FROM fct_orders t0"]
    parts += [f"JOIN fct_orders t{i} ON t{i}.order_id = t0.order_id" for i in range(1, n + 1)]
    return " ".join(parts)


def test_r18_join_limit() -> None:
    ok(_joins(8))
    assert_rejected(_joins(9), "R18")
    commas = ", ".join(f"fct_orders t{i}" for i in range(10))
    assert_rejected(f"SELECT t0.order_id FROM {commas}", "R18")  # comma joins count too


def _nested(depth: int) -> str:
    sql = "SELECT order_id FROM fct_orders"
    for i in range(depth - 1):
        sql = f"SELECT order_id FROM ({sql}) q{i}"
    return sql


def test_r19_nesting_limit() -> None:
    ok(_nested(6))
    assert_rejected(_nested(7), "R19")
    where = "SELECT order_id FROM fct_orders"
    for _ in range(6):
        where = f"SELECT order_id FROM fct_orders WHERE order_id IN ({where})"
    assert_rejected(where, "R19")


# =============================================================================== R22 LIMIT bypass
@pytest.mark.parametrize(
    ("sql", "expected_limit"),
    [
        ("SELECT order_id FROM fct_orders", CAP),
        ("SELECT order_id FROM fct_orders LIMIT 5", 5),
        ("SELECT order_id FROM fct_orders LIMIT 100000000", CAP),
        ("SELECT order_id FROM fct_orders LIMIT ALL", CAP),
        ("SELECT order_id FROM fct_orders LIMIT NULL", CAP),
        ("SELECT order_id FROM fct_orders LIMIT (SELECT 100000000)", CAP),
        ("SELECT order_id FROM fct_orders LIMIT 10 + 1000000", CAP),
        ("SELECT order_id FROM fct_orders FETCH FIRST 100000000 ROWS ONLY", CAP),
        ("SELECT order_id FROM fct_orders FETCH FIRST 5 ROWS ONLY", 5),
        ("SELECT order_id FROM (SELECT order_id FROM fct_orders LIMIT 100000000) x", CAP),
        ("SELECT order_id FROM fct_orders UNION ALL SELECT order_id FROM fct_returns", CAP),
        ("SELECT order_id FROM fct_orders ORDER BY order_id LIMIT 3 OFFSET 10", 3),
    ],
)
def test_root_limit_is_enforced_on_the_ast(sql: str, expected_limit: int) -> None:
    out = ok(sql)
    assert out.row_limit == expected_limit
    assert (
        out.sql.rstrip().endswith(f"LIMIT {expected_limit}")
        or f"LIMIT {expected_limit} OFFSET" in out.sql
    )
    assert "100000000" not in out.sql.split("LIMIT")[-1]


def test_limit_follows_configured_max_rows() -> None:
    assert ok("SELECT order_id FROM fct_orders", max_rows=50).row_limit == 51
    assert ok("SELECT order_id FROM fct_orders LIMIT 20", max_rows=50).row_limit == 20


@pytest.mark.parametrize(
    "sql",
    [
        "SELECT order_id FROM fct_orders OFFSET (SELECT 5)",
        "SELECT order_id FROM fct_orders LIMIT 5 OFFSET 1 + 1",
    ],
)
def test_r22_non_literal_offset(sql: str) -> None:
    assert_rejected(sql, "R22")


def test_parenthesised_root_cannot_bypass_the_limit() -> None:
    sql = "(SELECT order_id FROM fct_orders LIMIT 100000000)"
    try:
        out = ok(sql)
    except SqlRejected:
        return
    assert out.row_limit == CAP and "100000000" not in out.sql


# =============================================================================== R21 / unicode
@pytest.mark.parametrize(
    ("sql", "expected"),
    [
        ("SELECT order_id FROM fct_" + chr(0x043E) + "rders", ("R12",)),  # Cyrillic 'o' homoglyph
        ("SELECT order_id FROM " + chr(0xFF46) + "ct_orders", ("R12", "R02")),  # full-width 'f'
        ('SELECT order_id FROM "fct_orders\u200b"', ("R21", "R12")),  # zero-width space
        ('SELECT "order\nid" FROM fct_orders', ("R21", "R13")),
        ("SELECT order_id FROM " + "x" * 64, ("R21", "R12")),
        ('SELECT "' + "é" * 40 + '" FROM fct_orders', ("R21", "R13")),  # 80 bytes
        ('SELECT U&"customer\\005fid" FROM fct_orders', ("R13", "R02", "R21")),
        ('SELECT order_id FROM U&"kpi\\005fparams"', ("R12", "R02", "R21")),
    ],
)
def test_unicode_and_identifier_edge_cases(sql: str, expected: tuple[str, ...]) -> None:
    assert_rejected(sql, *expected)


def test_unicode_escaped_identifier_never_reaches_postgres_in_escaped_form() -> None:
    sql = 'SELECT order_id FROM U&"fct\\005forders"'
    try:
        out = ok(sql)
    except SqlRejected:
        return
    assert "U&" not in out.sql and '"mart"."fct_orders"' in out.sql


def test_rejection_carries_safe_user_message() -> None:
    with pytest.raises(SqlRejected) as info:
        validate_sql("SELECT * FROM core.customers", POLICY, MAX_ROWS)
    err = info.value
    assert err.user_message == "The query was rejected by the safety rules."
    assert "R11" in err.detail
