"""Apply the idempotent DDL in ``sql/ddl`` (core + ops). Runs as the schema owner (mgip_app)."""

from __future__ import annotations

import logging
import re
from pathlib import Path

from sqlalchemy import Engine, text

from mgip.config.settings import PROJECT_ROOT, get_settings
from mgip.exceptions import PipelineError

log = logging.getLogger(__name__)

DDL_DIR = PROJECT_ROOT / "sql" / "ddl"


def ddl_files(ddl_dir: Path = DDL_DIR) -> list[Path]:
    files = sorted(ddl_dir.glob("*.sql"))
    if not files:
        raise PipelineError(f"No DDL files found in {ddl_dir}")
    return files


_VERSION = re.compile(r"INSERT INTO ops\.schema_migrations \(version\) VALUES \('([^']+)'\)")


def migration_version(sql: str) -> str | None:
    """The ops.schema_migrations version a DDL file records, if any."""
    m = _VERSION.search(sql)
    return m.group(1) if m else None


def apply_ddl(engine: Engine, ddl_dir: Path = DDL_DIR, agent_role: str | None = None) -> list[str]:
    """Apply the DDL files in name order in one transaction. Returns the files executed.

    A file that records a migration version runs once: it is skipped when that version is already
    in ops.schema_migrations. A later migration may therefore supersede an earlier one (e.g. 005
    widens the command CHECK that 003 created) without the earlier file being re-run against data
    it no longer accepts. Files without a version (001) are idempotent and run every time.

    ``agent_role`` (default MGIP_AGENT_USER) is exposed to the DDL as the transaction-local setting
    ``mgip.agent_role`` (used by 006_agent_allowlist.sql).
    """
    applied: list[str] = []
    if agent_role is None:
        agent_role = get_settings().mgip_agent_user
    with engine.begin() as conn:
        conn.execute(text("SELECT set_config('mgip.agent_role', :r, true)"), {"r": agent_role})
        recorded: set[str] = set()
        if conn.execute(text("SELECT to_regclass('ops.schema_migrations')")).scalar_one():
            recorded = set(
                conn.execute(text("SELECT version FROM ops.schema_migrations")).scalars()
            )
        for path in ddl_files(ddl_dir):
            sql = path.read_text(encoding="utf-8")
            version = migration_version(sql)
            if version is not None and version in recorded:
                log.debug("DDL %s already applied (%s)", path.name, version)
                continue
            # Multi-statement scripts without parameters run through the driver directly
            conn.exec_driver_sql(sql)
            applied.append(path.name)
            if version is not None:
                recorded.add(version)
            log.info("applied DDL %s", path.name)
    return applied


def core_tables_present(engine: Engine, tables: tuple[str, ...]) -> list[str]:
    """Return the expected core tables that do not exist yet."""
    with engine.connect() as conn:
        found = set(
            conn.execute(
                text("SELECT table_name FROM information_schema.tables WHERE table_schema = 'core'")
            ).scalars()
        )
    return [t for t in tables if t not in found]
