"""ops.pipeline_runs / ops.data_quality_results bookkeeping.

Monitoring writes use their own short transactions, so a failed (rolled back) load still
leaves a 'failed' record. A run is marked 'succeeded' only after the work has committed.
"""

from __future__ import annotations

import json
import logging
import re
from collections.abc import Iterable
from typing import Any

from sqlalchemy import Engine, text

log = logging.getLogger(__name__)

_URL_CREDENTIALS = re.compile(r"(://[^:/@\s]+):[^@\s]+@")
_PASSWORD_KV = re.compile(r"(password\s*=\s*)\S+", re.IGNORECASE)
MAX_ERROR_CHARS = 4000


def sanitize_error(message: str) -> str:
    """Strip anything that looks like a credential before persisting or logging an error."""
    cleaned = _URL_CREDENTIALS.sub(r"\1:***@", message)
    cleaned = _PASSWORD_KV.sub(r"\1***", cleaned)
    return cleaned[:MAX_ERROR_CHARS]


class PipelineRun:
    def __init__(
        self, engine: Engine, run_id: str, command: str, manifest: dict[str, Any] | None
    ) -> None:
        self.engine = engine
        self.run_id = run_id
        self.command = command
        self.manifest = manifest or {}
        self.pipeline_run_id: int | None = None

    def start(self) -> int:
        with self.engine.begin() as conn:
            pid = conn.execute(
                text(
                    "INSERT INTO ops.pipeline_runs "
                    "(run_id, command, profile, seed, dataset_fingerprint, status) "
                    "VALUES (:run_id, :command, :profile, :seed, :fp, 'running') "
                    "RETURNING pipeline_run_id"
                ),
                {
                    "run_id": self.run_id,
                    "command": self.command,
                    "profile": self.manifest.get("profile"),
                    "seed": self.manifest.get("seed"),
                    "fp": self.manifest.get("dataset_fingerprint"),
                },
            ).scalar_one()
        self.pipeline_run_id = int(pid)
        return self.pipeline_run_id

    def _finish(
        self,
        status: str,
        rows_loaded: int | None,
        row_counts: dict[str, int] | None,
        details: dict[str, Any] | None,
        error: str | None,
    ) -> None:
        if self.pipeline_run_id is None:
            return
        with self.engine.begin() as conn:
            conn.execute(
                text(
                    "UPDATE ops.pipeline_runs SET status = :status, completed_at = now(), "
                    "duration_seconds = EXTRACT(EPOCH FROM now() - started_at), "
                    "rows_loaded = :rows, "
                    "row_counts = CAST(:counts AS jsonb), details = CAST(:details AS jsonb), "
                    "error_message = :error WHERE pipeline_run_id = :id AND status = 'running'"
                ),
                {
                    "status": status,
                    "rows": rows_loaded,
                    "counts": json.dumps(row_counts) if row_counts is not None else None,
                    "details": json.dumps(details, default=str) if details is not None else None,
                    "error": error,
                    "id": self.pipeline_run_id,
                },
            )

    def succeed(
        self,
        rows_loaded: int | None = None,
        row_counts: dict[str, int] | None = None,
        details: dict[str, Any] | None = None,
    ) -> None:
        self._finish("succeeded", rows_loaded, row_counts, details, None)

    def fail(self, error: str, details: dict[str, Any] | None = None) -> None:
        self._finish("failed", None, None, details, sanitize_error(error) or "unknown error")

    def record_checks(self, checks: Iterable[dict[str, Any]]) -> int:
        rows = [
            {
                "pid": self.pipeline_run_id,
                "family": c["family"],
                "name": c["name"][:1000],
                "severity": c["severity"],
                "passed": bool(c["passed"]),
                "violations": int(c["violations"]),
                "detail": (c.get("detail") or None),
            }
            for c in checks
        ]
        if not rows or self.pipeline_run_id is None:
            return 0
        with self.engine.begin() as conn:
            conn.execute(
                text(
                    "INSERT INTO ops.data_quality_results "
                    "(pipeline_run_id, check_family, check_name, severity, passed, "
                    "violations, detail) "
                    "VALUES (:pid, :family, :name, :severity, :passed, :violations, :detail)"
                ),
                rows,
            )
        return len(rows)


def last_successful_load(engine: Engine) -> dict[str, Any] | None:
    with engine.connect() as conn:
        row = (
            conn.execute(
                text(
                    "SELECT run_id, dataset_fingerprint, completed_at FROM ops.pipeline_runs "
                    "WHERE command = 'load' AND status = 'succeeded' "
                    "ORDER BY completed_at DESC LIMIT 1"
                )
            )
            .mappings()
            .first()
        )
    return dict(row) if row else None
