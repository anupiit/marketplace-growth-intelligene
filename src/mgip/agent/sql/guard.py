"""AST-based SQL validator for agent-generated queries (pure: no database access, no LLM).

The validator parses with sqlglot (PostgreSQL dialect) and decides on the syntax tree - never on
regular expressions over the SQL text. A query is accepted only if it is a single read-only
SELECT over allowlisted mart objects and columns, using allowlisted functions and casts, within
structural limits. The SQL that is returned (and the only SQL the executor runs) is REGENERATED
from the validated tree: fully qualified, comments removed, with an enforced root LIMIT. This
closes most parser-differential tricks (comments, odd quoting) because PostgreSQL never sees the
original text.

The validator is the first of two independent controls; PostgreSQL privileges on mgip_agent
(sql/ddl/006, src/mgip/agent/sql/grants.py) are the second and hold even if this module is wrong.

Rule ids (stable; used in audit logs and in the test report):
  R01 size          empty, NUL/control characters, or longer than limits.max_sql_chars
  R02 parse         not parseable as PostgreSQL
  R03 statements    not exactly one statement
  R04 root          root is not SELECT / UNION / INTERSECT / EXCEPT
  R05 statement     a DML/DDL/utility node anywhere (data-modifying CTE, COPY, SET, ...)
  R06 select_into   SELECT ... INTO
  R07 locking       FOR UPDATE / FOR SHARE / ...
  R08 recursive     WITH RECURSIVE
  R09 parameter     bind parameters / placeholders ($1, :name, %s, ?)
  R10 catalog       system catalog / information_schema / pg_* relations
  R11 schema        a schema other than mart, or a catalog (database) qualifier
  R12 table         a relation that is not allowlisted, or a table function
  R13 column        a column that is not allowlisted (incl. whole-row references)
  R14 function      a function that is not on the explicit allowlist
  R15 dangerous     a known-dangerous function (pg_sleep, set_config, dblink, nextval, file I/O..)
  R16 cast          a cast to a type outside the allowlist (regclass, oid, json, ...)
  R17 literal       a literal longer than limits.max_string_literal_chars
  R18 joins         more than limits.max_joins joins
  R19 nesting       query nesting deeper than limits.max_nesting_depth
  R20 construct     LATERAL, TABLESAMPLE, NATURAL JOIN, dotted function calls, stray '*', ...
  R21 identifier    identifier longer than 63 bytes or containing control characters
  R22 limit         LIMIT/OFFSET that is not a plain non-negative integer literal (OFFSET only;
                    an unsafe LIMIT is replaced, never trusted)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import sqlglot
from sqlglot import exp
from sqlglot.errors import OptimizeError, ParseError, SqlglotError, TokenError
from sqlglot.optimizer.normalize_identifiers import normalize_identifiers
from sqlglot.optimizer.qualify import qualify
from sqlglot.optimizer.scope import Scope, traverse_scope

from mgip.agent.errors import SqlRejected
from mgip.agent.sql.policy import ValidatorPolicy

DIALECT = "postgres"
PG_IDENTIFIER_MAX_BYTES = 63

# ------------------------------------------------------------------------------ allowlists
# sqlglot expression classes (by name, so a sqlglot upgrade that drops one fails closed). Lines:
# (sqlglot models the boolean connectors AND / OR as Func subclasses, hence `And Or`; fixed 7C)
# aggregates, window functions, conditionals, numeric, date/time, text, casts and predicates.
ALLOWED_FUNCTION_CLASSES: frozenset[str] = frozenset(
    """
    Count Sum Avg Min Max Stddev StddevPop StddevSamp Variance
    VariancePop Corr PercentileCont PercentileDisc Mode GroupConcat ArrayAgg
    LogicalAnd LogicalOr AnyValue
    RowNumber Rank DenseRank Ntile Lag Lead FirstValue LastValue
    PercentRank CumeDist
    Case If Coalesce Nullif Greatest Least
    And Or
    Round Abs Ceil Floor Sqrt Ln Log Exp Pow Sign Trunc Cbrt
    WidthBucket
    Extract TimestampTrunc DateTrunc TimeToStr StrToDate CurrentDate
    CurrentTimestamp Date DateBin Interval
    Lower Upper Length Substring Trim Concat StrPosition Replace Left
    Right SplitPart Initcap StartsWith
    Cast Exists Array
    """.split()
)
# functions sqlglot does not model (exp.Anonymous), by lower-case name
ALLOWED_ANONYMOUS_FUNCTIONS: frozenset[str] = frozenset(
    ("age", "make_date", "isfinite", "cardinality")
)

# explicit deny list: only for a clearer rule id (R15); everything not allowlisted is denied anyway
DANGEROUS_FUNCTIONS: frozenset[str] = frozenset(
    """
    pg_sleep pg_sleep_for pg_sleep_until set_config current_setting nextval
    setval currval lastval dblink dblink_exec dblink_connect lo_import
    lo_export lo_get lo_put pg_read_file pg_read_binary_file pg_ls_dir
    pg_stat_file pg_terminate_backend pg_cancel_backend pg_reload_conf
    query_to_xml query_to_xml_and_xmlschema table_to_xml cursor_to_xml
    database_to_xml schema_to_xml txid_current pg_advisory_lock
    pg_advisory_xact_lock copy version current_user session_user current_role
    current_database current_schema current_schemas inet_server_addr
    inet_client_addr pg_backend_pid row_to_json to_json to_jsonb json_agg
    jsonb_agg xmlagg has_table_privilege has_column_privilege repeat generate_series
    """.split()
)
DANGEROUS_PREFIXES = ("pg_", "lo_", "dblink", "has_", "txid_", "xml", "query_to_", "set_")
DANGEROUS_CLASSES: frozenset[str] = frozenset(
    """
    CurrentUser SessionUser CurrentVersion CurrentDatabase CurrentSchema
    CurrentRole Repeat ExplodingGenerateSeries GenerateSeries Explode Unnest
    Rand Format JSONArrayAgg MD5
    """.split()
)

ALLOWED_CAST_TYPES: frozenset[str] = frozenset(
    """
    TINYINT SMALLINT INT BIGINT DECIMAL DOUBLE FLOAT TEXT VARCHAR
    CHAR NCHAR NVARCHAR DATE TIMESTAMP TIMESTAMPTZ INTERVAL BOOLEAN
    """.split()
)

SYSTEM_SCHEMAS = frozenset({"pg_catalog", "information_schema", "pg_toast"})

# statement / utility nodes that must never appear anywhere in the tree (names, fail closed)
FORBIDDEN_NODE_CLASSES: tuple[str, ...] = tuple(
    """
    Insert Update Delete Merge Create Drop Alter AlterColumn TruncateTable Copy Set SetItem
    Transaction Commit Rollback Grant Revoke Command Into Lock Pragma Use Kill Describe Show
    Cache Uncache Analyze Comment LoadData Refresh Execute Declare Summarize
    """.split()
)
_FORBIDDEN_TYPES = tuple(getattr(exp, n) for n in FORBIDDEN_NODE_CLASSES if hasattr(exp, n))
_BAD_CONSTRUCTS = tuple(
    getattr(exp, n)
    for n in ("Lateral", "TableSample", "Dot", "Pivot", "Unpivot")
    if hasattr(exp, n)
)
_PARAM_TYPES = tuple(
    getattr(exp, n) for n in ("Placeholder", "Parameter", "SessionParameter") if hasattr(exp, n)
)
_LITERAL_TYPES = tuple(
    getattr(exp, n)
    for n in (
        "Literal",
        "HexString",
        "BitString",
        "ByteString",
        "RawString",
        "National",
        "UnicodeString",
    )
    if hasattr(exp, n)
)


@dataclass(frozen=True)
class ValidatedSQL:
    """A query that passed every rule. ``sql`` is the regenerated text the executor runs."""

    sql: str
    tables: tuple[str, ...]
    columns: tuple[str, ...]  # "object.column"
    row_limit: int  # LIMIT applied at the root (max_rows + 1 lets the executor detect truncation)


class _Violations:
    def __init__(self) -> None:
        self.items: list[tuple[str, str]] = []

    def add(self, rule: str, message: str) -> None:
        if (rule, message) not in self.items:
            self.items.append((rule, message))

    def raise_if_any(self) -> None:
        if self.items:
            raise SqlRejected(self.items)


def _fail(rule: str, message: str) -> SqlRejected:
    return SqlRejected([(rule, message)])


# ------------------------------------------------------------------------------ helpers
def _function_name(node: exp.Func) -> str:
    if isinstance(node, exp.Anonymous):
        return str(node.this).lower()
    return node.sql_name().lower() if hasattr(node, "sql_name") else type(node).__name__.lower()


def _is_dangerous_name(name: str) -> bool:
    return name in DANGEROUS_FUNCTIONS or name.startswith(DANGEROUS_PREFIXES)


def _query_depth(node: exp.Expression) -> int:
    depth = 0
    cur: Any = node
    while cur is not None:
        if isinstance(cur, exp.Select):
            depth += 1
        cur = cur.parent
    return depth


def _int_literal(node: exp.Expression | None) -> int | None:
    """A plain non-negative integer literal, else None."""
    if isinstance(node, exp.Literal) and not node.is_string and node.this.isdigit():
        return int(node.this)
    return None


def _existing_limit(root: exp.Expression) -> tuple[bool, int | None]:
    """(has_limit, value or None when not a plain integer literal)."""
    lim = root.args.get("limit")
    if lim is None:
        return False, None
    if isinstance(lim, exp.Limit):
        return True, _int_literal(lim.expression)
    if isinstance(lim, exp.Fetch):
        return True, _int_literal(lim.args.get("count"))
    return True, None


def _check_identifiers(tree: exp.Expression, v: _Violations) -> None:
    for ident in tree.find_all(exp.Identifier):
        name = str(ident.this)
        if len(name.encode("utf-8")) > PG_IDENTIFIER_MAX_BYTES:
            v.add("R21", f"identifier longer than {PG_IDENTIFIER_MAX_BYTES} bytes")
        if any(not ch.isprintable() for ch in name):
            v.add("R21", "identifier contains control characters")


def _check_nodes(  # noqa: PLR0912 (one flat pass over the tree, one branch per rule)
    tree: exp.Expression, policy: ValidatorPolicy, v: _Violations
) -> None:
    limits = policy.limits
    joins = 0
    for node in tree.walk():
        if isinstance(node, _FORBIDDEN_TYPES):
            v.add("R05", f"statement type not allowed: {type(node).__name__.upper()}")
        if isinstance(node, exp.Select):
            if node.args.get("into"):
                v.add("R06", "SELECT ... INTO is not allowed")
            if node.args.get("locks"):
                v.add("R07", "row locking clauses (FOR UPDATE/SHARE) are not allowed")
            depth = _query_depth(node)
            if depth > limits.max_nesting_depth:
                v.add("R19", f"query nesting depth {depth} exceeds {limits.max_nesting_depth}")
        if isinstance(node, exp.With) and node.args.get("recursive"):
            v.add("R08", "WITH RECURSIVE is not allowed")
        if isinstance(node, exp.CTE) and not isinstance(node.this, exp.Query):
            v.add("R05", "a CTE must be a SELECT")
        if isinstance(node, _PARAM_TYPES):
            v.add("R09", "bind parameters / placeholders are not allowed")
        if isinstance(node, _BAD_CONSTRUCTS):
            v.add("R20", f"construct not allowed: {type(node).__name__.upper()}")
        if isinstance(node, exp.Join):
            joins += 1
            # NATURAL joins on every same-named column, including non-allowlisted ones
            if str(node.args.get("method") or "").upper() == "NATURAL":
                v.add("R20", "NATURAL JOIN is not allowed; use JOIN ... ON / USING")
        if isinstance(node, _LITERAL_TYPES):
            text_value = str(node.this) if node.this is not None else ""
            if len(text_value) > limits.max_string_literal_chars:
                v.add("R17", f"literal longer than {limits.max_string_literal_chars} characters")
        if isinstance(node, exp.Cast):
            to = node.args.get("to")
            type_name = (
                to.this.name
                if isinstance(to, exp.DataType) and isinstance(to.this, exp.DataType.Type)
                else None
            )
            if type(to) is not exp.DataType or type_name not in ALLOWED_CAST_TYPES:
                v.add("R16", f"cast to type not allowed: {to.sql(DIALECT) if to else '?'}")
        if isinstance(node, exp.Func):
            _check_function(node, v)
        # bare '*' only as count(*), t.* or in a select list (expanded later by qualify)
        if isinstance(node, exp.Star) and not isinstance(
            node.parent, (exp.Count, exp.Column, exp.Select)
        ):
            v.add("R20", "'*' is only allowed in a select list or count(*)")
    if joins > limits.max_joins:
        v.add("R18", f"{joins} joins exceed the limit of {limits.max_joins}")


def _check_function(node: exp.Func, v: _Violations) -> None:
    cls = type(node).__name__
    name = _function_name(node)
    if isinstance(node, exp.Anonymous):
        if _is_dangerous_name(name):
            v.add("R15", f"function not allowed: {name}")
        elif name not in ALLOWED_ANONYMOUS_FUNCTIONS:
            v.add("R14", f"function not on the allowlist: {name}")
        return
    if cls in DANGEROUS_CLASSES:
        v.add("R15", f"function not allowed: {name}")
    elif cls not in ALLOWED_FUNCTION_CLASSES:
        v.add("R14", f"function not on the allowlist: {name}")


def _cte_names(tree: exp.Expression) -> set[str]:
    return {cte.alias_or_name for cte in tree.find_all(exp.CTE)}


def _check_tables_pre(tree: exp.Expression, policy: ValidatorPolicy, v: _Violations) -> None:
    ctes = _cte_names(tree)
    for table in tree.find_all(exp.Table):
        if not isinstance(table.this, exp.Identifier):
            v.add("R12", "table functions are not allowed in FROM")
            continue
        name, db, catalog = table.name, table.db, table.catalog
        if catalog:
            v.add("R11", "database-qualified names are not allowed")
        if (
            db in SYSTEM_SCHEMAS
            or db.startswith("pg_")
            or name.startswith("pg_")
            or (not db and name in SYSTEM_SCHEMAS)
        ):
            v.add("R10", f"system catalog access is not allowed: {table.sql(DIALECT)}")
            continue
        if db and db != policy.schema:
            v.add("R11", f"schema not allowed: {db}")
            continue
        if not db and name in ctes:
            continue
        if name not in policy.tables:
            v.add("R12", f"relation not allowlisted: {name}")


def _resolve_source(scope: Scope, alias: str) -> exp.Expression | Scope | None:
    cur: Scope | None = scope
    while cur is not None:
        src = cur.sources.get(alias)
        if src is not None:
            return src
        cur = cur.parent
    return None


def _check_after_qualify(  # noqa: PLR0912 (one branch per rule)
    tree: exp.Expression, policy: ValidatorPolicy, v: _Violations
) -> tuple[set[str], set[str]]:
    tables: set[str] = set()
    columns: set[str] = set()
    for table in tree.find_all(exp.Table):
        if table.db:
            if table.db != policy.schema or table.name not in policy.tables:
                v.add("R12", f"relation not allowlisted: {table.sql(DIALECT)}")
            else:
                tables.add(table.name)
    table_column = getattr(exp, "TableColumn", None)
    if table_column is not None:
        for node in tree.find_all(table_column):
            v.add("R13", f"whole-row reference is not allowed: {node.name}")
    for scope in traverse_scope(tree):
        for col in scope.columns:
            if not col.table:
                # Either a select-list alias reference (ORDER BY / GROUP BY alias) or a
                # PostgreSQL whole-row reference ("SELECT o FROM t o" returns EVERY column of t,
                # including non-allowlisted ones). A bare name that is a source is the latter.
                if _resolve_source(scope, col.name) is not None:
                    v.add("R13", f"whole-row reference is not allowed: {col.name}")
                continue
            src = _resolve_source(scope, col.table)
            if src is None:
                v.add("R13", f"unresolved column reference: {col.sql(DIALECT)}")
            elif isinstance(src, exp.Table):
                allowed = policy.tables.get(src.name, frozenset())
                if col.name not in allowed:
                    v.add("R13", f"column not allowlisted: {src.name}.{col.name}")
                else:
                    columns.add(f"{src.name}.{col.name}")
    for star in tree.find_all(exp.Star):
        if not isinstance(star.parent, exp.Count):
            v.add("R20", "'*' could not be expanded to allowlisted columns")
    return tables, columns


def _enforce_limit(root: exp.Expression, max_rows: int, v: _Violations) -> int:
    cap = max_rows + 1
    has_limit, value = _existing_limit(root)
    limit = cap if not has_limit or value is None else min(value, cap)
    offset = root.args.get("offset")
    if (
        offset is not None
        and _int_literal(offset.expression if isinstance(offset, exp.Offset) else offset) is None
    ):
        v.add("R22", "OFFSET must be a non-negative integer literal")
    root.set("limit", exp.Limit(expression=exp.Literal.number(limit)))
    return limit


# ------------------------------------------------------------------------------ entry point
def validate_sql(sql: str, policy: ValidatorPolicy, max_rows: int) -> ValidatedSQL:
    """Validate agent SQL and return the safe, regenerated query, or raise SqlRejected."""
    limits = policy.limits
    if not isinstance(sql, str) or not sql.strip():
        raise _fail("R01", "empty query")
    if len(sql) > limits.max_sql_chars:
        raise _fail("R01", f"query longer than {limits.max_sql_chars} characters")
    if "\x00" in sql:
        raise _fail("R01", "query contains NUL characters")
    if max_rows < 1:
        raise _fail("R22", "max_rows must be positive")

    try:
        statements = [s for s in sqlglot.parse(sql, dialect=DIALECT) if s is not None]
    except (ParseError, TokenError) as exc:
        raise _fail("R02", f"not valid PostgreSQL: {type(exc).__name__}") from exc
    except (SqlglotError, RecursionError, ValueError) as exc:
        raise _fail("R02", f"could not be parsed: {type(exc).__name__}") from exc
    if len(statements) != 1:
        raise _fail("R03", f"exactly one statement is allowed (got {len(statements)})")
    tree = statements[0]
    if not isinstance(tree, (exp.Select, exp.SetOperation)):
        raise _fail("R04", f"only SELECT queries are allowed (got {type(tree).__name__.upper()})")

    tree = normalize_identifiers(tree, dialect=DIALECT)  # unquoted -> lower case, quoted kept
    v = _Violations()
    _check_identifiers(tree, v)
    _check_nodes(tree, policy, v)
    _check_tables_pre(tree, policy, v)
    v.raise_if_any()

    try:
        qualified = qualify(
            tree,
            dialect=DIALECT,
            db=policy.schema,
            schema=policy.sqlglot_schema(),
            validate_qualify_columns=True,
            quote_identifiers=True,
            identify=True,
        )
    except OptimizeError as exc:
        raise _fail("R13", f"column or relation not allowlisted: {exc}") from exc
    except (SqlglotError, KeyError, ValueError, RecursionError) as exc:
        raise _fail("R13", f"could not resolve columns: {type(exc).__name__}") from exc

    tables, columns = _check_after_qualify(qualified, policy, v)
    row_limit = _enforce_limit(qualified, max_rows, v)
    v.raise_if_any()

    out = qualified.sql(dialect=DIALECT, comments=False)
    # round trip: the regenerated text must itself be one SELECT (guards generator quirks)
    try:
        again = [s for s in sqlglot.parse(out, dialect=DIALECT) if s is not None]
    except SqlglotError as exc:
        raise _fail("R02", "regenerated query does not parse") from exc
    if len(again) != 1 or not isinstance(again[0], (exp.Select, exp.SetOperation)):
        raise _fail("R04", "regenerated query is not a single SELECT")
    return ValidatedSQL(
        sql=out, tables=tuple(sorted(tables)), columns=tuple(sorted(columns)), row_limit=row_limit
    )
