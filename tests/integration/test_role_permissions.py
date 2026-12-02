"""Least-privilege roles: mgip_bi reads all of mart, mgip_agent only its allowlist (Phase 7B);
neither can ever write or reach core/ops."""

from __future__ import annotations

from collections.abc import Iterator

import pytest
from sqlalchemy import Engine, text
from sqlalchemy.exc import DBAPIError

pytestmark = pytest.mark.integration


@pytest.fixture
def mart_probe(app_engine: Engine) -> Iterator[str]:
    """A throwaway mart object created by the owner (Phase 4 will build the real ones)."""
    with app_engine.begin() as conn:
        conn.execute(text("CREATE TABLE IF NOT EXISTS mart.it_probe AS SELECT 1 AS x"))
    yield "mart.it_probe"
    with app_engine.begin() as conn:
        conn.execute(text("DROP TABLE IF EXISTS mart.it_probe"))


def denied(engine: Engine, sql: str) -> bool:
    try:
        with engine.begin() as conn:
            conn.execute(text(sql))
    except DBAPIError as exc:
        return (
            "permission denied" in str(exc.orig).lower()
            or "read-only transaction" in str(exc.orig).lower()
        )
    return False


@pytest.mark.parametrize("role", ["bi", "agent"])
@pytest.mark.parametrize(
    "sql",
    [
        "SELECT count(*) FROM core.orders",
        "SELECT count(*) FROM core.customers",
        "SELECT count(*) FROM ops.pipeline_runs",
        "SELECT count(*) FROM ops.data_quality_results",
        "INSERT INTO core.categories VALUES (999, 'x', NULL, 0.1)",
        "DELETE FROM core.orders",
        "TRUNCATE core.reviews",
        "CREATE TABLE mart.should_fail (x int)",
        "CREATE TABLE core.should_fail (x int)",
        "CREATE TABLE public.should_fail (x int)",
    ],
)
def test_consumers_cannot_touch_core_ops_or_write(
    role: str, sql: str, request: pytest.FixtureRequest
) -> None:
    engine: Engine = request.getfixturevalue(f"{role}_engine")
    assert denied(engine, sql), f"{role} was allowed: {sql}"


def test_bi_reads_new_mart_objects_but_cannot_write_them(
    bi_engine: Engine, mart_probe: str
) -> None:
    """mgip_bi keeps its Phase 1 default privileges: every new mart object is readable."""
    with bi_engine.connect() as conn:
        assert conn.execute(text(f"SELECT x FROM {mart_probe}")).scalar_one() == 1
    assert denied(bi_engine, f"INSERT INTO {mart_probe} VALUES (2)")
    assert denied(bi_engine, f"DROP TABLE {mart_probe}")


def test_agent_cannot_read_or_write_unlisted_new_mart_objects(
    agent_engine: Engine, mart_probe: str
) -> None:
    """Phase 7B: no default privileges for mgip_agent; a new mart object is denied until it is
    allowlisted (config/agent_allowlist.yaml) and re-granted by the transform."""
    assert denied(agent_engine, f"SELECT x FROM {mart_probe}")
    assert denied(agent_engine, f"INSERT INTO {mart_probe} VALUES (2)")
    assert denied(agent_engine, f"DROP TABLE {mart_probe}")


def test_agent_session_settings(agent_engine: Engine) -> None:
    with agent_engine.connect() as conn:
        assert conn.execute(text("SHOW transaction_read_only")).scalar_one() == "on"
        assert conn.execute(text("SHOW statement_timeout")).scalar_one() not in ("0", "0ms")
        assert conn.execute(text("SELECT current_user")).scalar_one() == "mgip_agent"


def test_agent_cannot_escalate(agent_engine: Engine) -> None:
    assert denied(agent_engine, "SET TRANSACTION READ WRITE; CREATE TABLE mart.esc (x int)")
    assert denied(agent_engine, "SELECT pg_read_file('/etc/passwd')")


def test_app_owns_and_writes_core(app_engine: Engine) -> None:
    with app_engine.connect() as conn:
        owners = set(
            conn.execute(
                text(
                    "SELECT DISTINCT tableowner FROM pg_tables WHERE schemaname IN ('core', 'ops')"
                )
            ).scalars()
        )
        assert owners == {"mgip_app"}
        assert conn.execute(text("SHOW transaction_read_only")).scalar_one() == "off"


def test_consumers_have_no_grants_on_core_or_ops(app_engine: Engine) -> None:
    with app_engine.connect() as conn:
        grants = conn.execute(
            text(
                "SELECT grantee, table_schema, table_name, privilege_type FROM information_schema.role_table_grants "
                "WHERE grantee IN ('mgip_bi', 'mgip_agent') AND table_schema IN ('core', 'ops')"
            )
        ).all()
    assert grants == []
