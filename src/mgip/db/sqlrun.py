"""Deterministic execution of SQL files and assertion files.

Assertion conventions:
  * ``scalar``: the file returns a single row/column with a violation count (sql/quality/core).
  * ``rows``: the file is a single SELECT returning offending rows; zero rows means pass
    (sql/quality/mart). It is wrapped as ``SELECT count(*) FROM (<file>) q``.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Literal

from sqlalchemy import Connection

from mgip.exceptions import PipelineError

AssertionMode = Literal["scalar", "rows"]
_TRAILING_SEMICOLON = re.compile(r";\s*$")
_LINE_COMMENT = re.compile(r"--.*$", re.MULTILINE)


def sql_files(directory: Path) -> list[Path]:
    """SQL files in name order (NN_ prefixes define dependency order)."""
    return sorted(directory.glob("*.sql"))


def execute_file(conn: Connection, path: Path) -> None:
    sql = path.read_text(encoding="utf-8")
    if not sql.strip():
        raise PipelineError(f"Empty SQL file: {path.name}")
    conn.exec_driver_sql(sql)


def assertion_violations(conn: Connection, path: Path, mode: AssertionMode) -> int:
    sql = path.read_text(encoding="utf-8").strip()
    if mode == "scalar":
        return int(conn.exec_driver_sql(sql).scalar_one())
    body = _TRAILING_SEMICOLON.sub("", sql)
    if ";" in _LINE_COMMENT.sub("", body):
        raise PipelineError(f"{path.name}: a row-assertion must be a single SELECT statement")
    return int(
        # body is a repository SQL file, never user input
        conn.exec_driver_sql(f"SELECT count(*) FROM (\n{body}\n) AS q").scalar_one()  # noqa: S608
    )
