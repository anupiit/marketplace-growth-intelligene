"""`mgip quality`: run every core and mart assertion (read-only) and record the results in ops."""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from pathlib import Path

from sqlalchemy import Engine
from sqlalchemy.exc import DBAPIError

from mgip.config.settings import PROJECT_ROOT
from mgip.db.ddl import apply_ddl
from mgip.db.sqlrun import AssertionMode, assertion_violations, sql_files
from mgip.pipeline.monitoring import PipelineRun, last_successful_load

log = logging.getLogger(__name__)

SUITES: tuple[tuple[str, Path, AssertionMode], ...] = (
    ("core", PROJECT_ROOT / "sql" / "quality" / "core", "scalar"),
    ("mart", PROJECT_ROOT / "sql" / "quality" / "mart", "rows"),
)


@dataclass
class QualityResult:
    pipeline_run_id: int | None
    results: list[dict[str, object]] = field(default_factory=list)
    seconds: dict[str, float] = field(default_factory=dict)

    @property
    def failed(self) -> list[dict[str, object]]:
        return [r for r in self.results if not r["passed"]]

    @property
    def passed(self) -> bool:
        return bool(self.results) and not self.failed


def run_quality(engine: Engine) -> QualityResult:
    apply_ddl(engine)
    loaded = last_successful_load(engine) or {}
    monitor = PipelineRun(
        engine,
        str(loaded.get("run_id", "unknown")),
        "quality",
        {"dataset_fingerprint": loaded.get("dataset_fingerprint")},
    )
    result = QualityResult(monitor.start())
    try:
        for family, directory, mode in SUITES:
            for path in sql_files(directory):
                t = time.perf_counter()
                try:
                    # one read-only transaction per assertion: an error can't poison the rest
                    with engine.connect() as conn:
                        conn.exec_driver_sql("SET TRANSACTION READ ONLY")
                        conn.exec_driver_sql("SET LOCAL TimeZone = 'UTC'")
                        violations = assertion_violations(conn, path, mode)
                        conn.rollback()
                    detail = ""
                except DBAPIError as exc:  # e.g. mart not built yet: a failure, never a pass
                    violations, detail = (
                        1,
                        f"could not evaluate: {str(exc.orig).splitlines()[0][:300]}",
                    )
                result.seconds[f"{family}/{path.stem}"] = round(time.perf_counter() - t, 3)
                result.results.append(
                    {
                        "family": family,
                        "name": path.stem,
                        "severity": "error",
                        "passed": violations == 0,
                        "violations": violations,
                        "detail": detail,
                    }
                )
    except Exception as exc:
        monitor.fail(f"{type(exc).__name__}: {exc}")
        raise
    monitor.record_checks(result.results)
    details = {
        "seconds": result.seconds,
        "n_checks": len(result.results),
        "n_failed": len(result.failed),
    }
    if result.passed:
        monitor.succeed(details=details)
    else:
        names = ", ".join(f"{r['family']}/{r['name']}" for r in result.failed)
        monitor.fail(f"{len(result.failed)} assertion(s) failed: {names}", details=details)
    return result
