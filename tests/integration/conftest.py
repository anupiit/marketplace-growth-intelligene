"""Integration fixtures. Tests run against POSTGRES_TEST_DB, never the analytical database.

Run with:  pytest -m integration   (needs `docker compose up -d`)
"""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import pytest
from sqlalchemy import Engine, text
from sqlalchemy.exc import OperationalError

from mgip.config.settings import DbRole, get_settings
from mgip.db.ddl import apply_ddl
from mgip.db.engine import get_engine
from mgip.validation.validator import validate_run, write_report
from tests.fixtures.runs import make_run

pytestmark = pytest.mark.integration


def _engine(role: DbRole) -> Engine:
    settings = get_settings()
    assert settings.postgres_test_db != settings.postgres_db, (
        "integration tests must not use the main DB"
    )
    return get_engine(role, settings.postgres_test_db)


@pytest.fixture(scope="session")
def app_engine() -> Engine:
    engine = _engine("app")
    try:
        with engine.connect() as conn:
            conn.execute(text("SELECT 1"))
    except OperationalError as exc:  # pragma: no cover - environment dependent
        pytest.skip(f"PostgreSQL test database not reachable: {exc.__class__.__name__}")
    apply_ddl(engine)
    return engine


@pytest.fixture(scope="session")
def bi_engine(app_engine: Engine) -> Engine:
    return _engine("bi")


@pytest.fixture(scope="session")
def agent_engine(app_engine: Engine) -> Engine:
    return _engine("agent")


@pytest.fixture(scope="session")
def workspace(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Path]:
    root = tmp_path_factory.mktemp("integration")
    raw, processed = root / "raw", root / "processed"
    raw.mkdir()
    processed.mkdir()
    return {"raw": raw, "processed": processed}


@pytest.fixture(scope="session")
def validated_run(workspace: dict[str, Path]) -> Path:
    run = make_run(workspace["raw"], "it_small_s7")
    result = validate_run(run)
    assert result.passed, [c.name for c in result.errors]
    write_report(result, workspace["processed"])
    return run


@pytest.fixture
def fresh_ops(app_engine: Engine) -> Iterator[None]:
    yield


def core_counts(engine: Engine) -> dict[str, int]:
    from mgip.generation.schema import TABLE_ORDER  # noqa: PLC0415

    with engine.connect() as conn:
        return {
            t: int(conn.execute(text(f"SELECT count(*) FROM core.{t}")).scalar_one())
            for t in TABLE_ORDER
        }


def table_digest(engine: Engine, table: str, key: str) -> str:
    """Order-independent content fingerprint of a whole table."""
    with engine.connect() as conn:
        return str(
            conn.execute(
                text(f"SELECT md5(string_agg(t::text, '|' ORDER BY {key})) FROM core.{table} t")
            ).scalar_one()
        )
