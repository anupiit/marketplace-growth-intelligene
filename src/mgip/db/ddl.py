"""Apply the idempotent DDL in ``sql/ddl`` (core + ops). Runs as the schema owner (mgip_app)."""

from __future__ import annotations

import logging
from pathlib import Path

from sqlalchemy import Engine, text

from mgip.config.settings import PROJECT_ROOT
from mgip.exceptions import PipelineError

log = logging.getLogger(__name__)

DDL_DIR = PROJECT_ROOT / "sql" / "ddl"


def ddl_files(ddl_dir: Path = DDL_DIR) -> list[Path]:
    files = sorted(ddl_dir.glob("*.sql"))
    if not files:
        raise PipelineError(f"No DDL files found in {ddl_dir}")
    return files


def apply_ddl(engine: Engine, ddl_dir: Path = DDL_DIR) -> list[str]:
    """Run every DDL file in name order in one transaction. Returns the applied file names."""
    applied: list[str] = []
    with engine.begin() as conn:
        for path in ddl_files(ddl_dir):
            # Multi-statement scripts without parameters run through the driver directly
            conn.exec_driver_sql(path.read_text(encoding="utf-8"))
            applied.append(path.name)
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
