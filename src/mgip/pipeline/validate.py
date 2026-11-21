"""`mgip validate`: run the gate, write the JSON report and (optionally) record to ops."""

from __future__ import annotations

import logging
from pathlib import Path

from sqlalchemy import Engine

from mgip.db.ddl import apply_ddl
from mgip.pipeline.monitoring import PipelineRun
from mgip.validation.validator import ValidationResult, validate_run, write_report

log = logging.getLogger(__name__)


def validate_and_record(
    run_dir: Path, processed_root: Path, engine: Engine | None
) -> tuple[ValidationResult, Path, int | None]:
    """Validate a run. With an engine, record the run and every check in ops."""
    monitor: PipelineRun | None = None
    if engine is not None:
        apply_ddl(engine)
        manifest_stub = {"run_id": run_dir.name}
        monitor = PipelineRun(engine, run_dir.name, "validate", manifest_stub)
        monitor.start()
    try:
        result = validate_run(run_dir)
        report_path = write_report(result, processed_root)
    except Exception as exc:
        if monitor:
            monitor.fail(f"{type(exc).__name__}: {exc}")
        raise
    if monitor:
        monitor.manifest = result.manifest
        checks = [c.__dict__ for c in result.checks]
        monitor.record_checks(checks)
        summary = {
            "n_checks": len(result.checks),
            "n_errors": len(result.errors),
            "n_warnings": len(result.warnings),
            "report": str(report_path),
            "timings": result.timings,
        }
        if result.passed:
            monitor.succeed(details=summary)
        else:
            failed = "; ".join(f"[{c.family}] {c.name}: {c.violations}" for c in result.errors[:20])
            monitor.fail(
                f"{len(result.errors)} error-level check(s) failed: {failed}", details=summary
            )
    return result, report_path, monitor.pipeline_run_id if monitor else None
