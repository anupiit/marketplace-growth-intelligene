"""Execute VALIDATED agent SQL as mgip_agent, read-only, bounded in time, rows and bytes.

Only a :class:`ValidatedSQL` (the output of guard.validate_sql) is accepted - never a raw string.
Defense in depth on top of the validator and the database grants:

  * the engine must authenticate as MGIP_AGENT_USER (never mgip_app or mgip_bi credentials), and
    current_user/session_user are re-checked on the live connection;
  * the transaction is READ ONLY, with a transaction-local statement_timeout and a search_path
    that resolves pg_catalog first and otherwise only mart;
  * the query runs through a server-side cursor and at most max_rows + 1 rows are fetched (the
    extra row only detects truncation), whatever the SQL's own LIMIT says;
  * the approximate text size of the fetched result is capped (AGENT_MAX_RESULT_BYTES);
  * database errors are mapped to stable codes; the user never sees driver messages;
  * the transaction is always rolled back.
"""

from __future__ import annotations

import logging
import time
import uuid
from dataclasses import dataclass
from typing import Any

import psycopg
from psycopg import errors as pg_errors
from sqlalchemy import Engine
from sqlalchemy.exc import SQLAlchemyError

from mgip.agent.errors import AgentError, ErrorCode
from mgip.agent.sql.guard import ValidatedSQL
from mgip.config.settings import get_settings
from mgip.db.engine import get_engine
from mgip.pipeline.monitoring import sanitize_error

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class QueryResult:
    columns: tuple[str, ...]
    rows: list[tuple[Any, ...]]
    truncated: bool  # more than max_rows rows existed; only max_rows are returned
    duration_ms: int
    approx_bytes: int

    @property
    def row_count(self) -> int:
        return len(self.rows)


def _value_size(value: Any) -> int:
    if value is None:
        return 4
    if isinstance(value, (bytes, bytearray, memoryview)):
        return len(value)
    return len(str(value).encode("utf-8"))


def _map_error(exc: BaseException) -> AgentError:
    if isinstance(exc, AgentError):
        return exc
    if isinstance(exc, pg_errors.QueryCanceled):
        return AgentError(ErrorCode.E_DB_TIMEOUT, "statement timeout")
    if isinstance(exc, (pg_errors.InsufficientPrivilege, pg_errors.ReadOnlySqlTransaction)):
        # a validated query should never reach a privilege error: treat as a security event
        log.warning(
            "agent query denied by PostgreSQL privileges (security event): %s", type(exc).__name__
        )
        return AgentError(ErrorCode.E_DB_PERMISSION, type(exc).__name__)
    detail = sanitize_error(f"{type(exc).__name__}: {exc}")[:300]
    return AgentError(ErrorCode.E_DB_OTHER, detail)


def _assert_agent_engine(engine: Engine) -> str:
    expected = get_settings().mgip_agent_user
    if engine.url.username != expected:
        raise AgentError(ErrorCode.E_SECURITY, "executor refused a non-agent database engine")
    return expected


def execute_validated(
    query: ValidatedSQL,
    *,
    engine: Engine | None = None,
    max_rows: int | None = None,
    timeout_ms: int | None = None,
    max_bytes: int | None = None,
) -> QueryResult:
    """Run a validated query and return at most ``max_rows`` rows (raises AgentError)."""
    if not isinstance(query, ValidatedSQL):
        raise AgentError(ErrorCode.E_SECURITY, "executor accepts validated SQL only")
    settings = get_settings()
    engine = engine or get_engine("agent")
    agent_user = _assert_agent_engine(engine)
    max_rows = max_rows or settings.agent_max_rows
    timeout_ms = min(
        timeout_ms or settings.agent_statement_timeout_ms, settings.agent_statement_timeout_ms
    )
    max_bytes = max_bytes or settings.agent_max_result_bytes
    if query.row_limit > max_rows + 1:
        raise AgentError(ErrorCode.E_SECURITY, "validated row limit exceeds the executor limit")

    started = time.perf_counter()
    try:
        with engine.connect() as conn:
            raw = conn.connection.driver_connection
            if not isinstance(raw, psycopg.Connection):
                raise AgentError(ErrorCode.E_SECURITY, "unexpected database driver")
            trans = conn.begin()
            try:
                with raw.cursor() as setup:
                    setup.execute("SET TRANSACTION READ ONLY")
                    setup.execute(f"SET LOCAL statement_timeout = {int(timeout_ms)}")
                    setup.execute("SET LOCAL search_path = pg_catalog, mart")
                    setup.execute("SELECT current_user, session_user")
                    who = setup.fetchone()
                if who is None or who[0] != agent_user or who[1] != agent_user:
                    raise AgentError(ErrorCode.E_SECURITY, "connection is not the agent role")
                # server-side cursor: rows stay on the server beyond what we fetch
                with raw.cursor(name=f"mgip_agent_{uuid.uuid4().hex[:12]}") as cur:
                    # validated, regenerated SQL; executed without client-side parameter parsing
                    cur.execute(query.sql)
                    fetched = cur.fetchmany(max_rows + 1)
                    description = cur.description or []
                columns = tuple(d.name for d in description)
                truncated = len(fetched) > max_rows
                rows = [tuple(r) for r in fetched[:max_rows]]
                size = 0
                for row in rows:
                    size += sum(_value_size(v) for v in row)
                    if size > max_bytes:
                        raise AgentError(
                            ErrorCode.E_RESULT_TOO_LARGE, f"result exceeds {max_bytes} bytes"
                        )
            finally:
                trans.rollback()
    except (AgentError, psycopg.Error, SQLAlchemyError) as exc:
        raise _map_error(exc) from None
    duration = int((time.perf_counter() - started) * 1000)
    return QueryResult(columns, rows, truncated, duration, size)
