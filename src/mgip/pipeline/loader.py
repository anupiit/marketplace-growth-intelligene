"""Load a validated run into ``core`` with COPY, atomically and idempotently.

Sequence:
  1. Gate: a passing validation report must exist for this run with the same dataset
     fingerprint, and every file's SHA-256 is re-verified (the bytes can't change after
     validation).
  2. Apply the idempotent DDL. Check the Arrow -> PostgreSQL type mapping for every column.
  3. One transaction: TRUNCATE all core tables, COPY the 11 tables in FK order, compare row
     counts with the manifest, run the cross-table SQL assertions (sql/quality/core). Any
     failure rolls everything back, leaving the previously loaded data untouched.
  4. ANALYZE, collect sizes, and mark the ops.pipeline_runs row 'succeeded' only after commit.

Reloading the same run replaces core with identical content (TRUNCATE + COPY), so records
are never appended twice.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pyarrow as pa
from sqlalchemy import Connection, Engine, text

from mgip.config.settings import PROJECT_ROOT
from mgip.db.copy import check_type_mapping, copy_arrow_table, fetch_pg_columns
from mgip.db.ddl import apply_ddl
from mgip.exceptions import DataValidationError, PipelineError
from mgip.generation.schema import TABLE_ORDER, TABLES
from mgip.pipeline.monitoring import PipelineRun, last_successful_load, sanitize_error
from mgip.validation.reader import read_table, verify_run_files
from mgip.validation.validator import read_report

log = logging.getLogger(__name__)

CORE = "core"
ASSERTIONS_DIR = PROJECT_ROOT / "sql" / "quality" / "core"


@dataclass
class LoadResult:
    run_id: str
    pipeline_run_id: int | None
    row_counts: dict[str, int] = field(default_factory=dict)
    copy_seconds: dict[str, float] = field(default_factory=dict)
    assertions: dict[str, int] = field(default_factory=dict)
    table_bytes: dict[str, int] = field(default_factory=dict)
    timings: dict[str, float] = field(default_factory=dict)
    replaced: dict[str, Any] | None = None

    @property
    def rows_loaded(self) -> int:
        return sum(self.row_counts.values())


def _assertion_files() -> list[Path]:
    return sorted(ASSERTIONS_DIR.glob("*.sql"))


def run_assertions(conn: Connection) -> dict[str, int]:
    return {
        p.stem: int(conn.exec_driver_sql(p.read_text(encoding="utf-8")).scalar_one())
        for p in _assertion_files()
    }


def check_validation_gate(processed_root: Path, manifest: dict[str, Any]) -> None:
    report = read_report(processed_root, manifest["run_id"])
    if report is None:
        raise PipelineError(
            f"No validation report for run '{manifest['run_id']}'. Run `mgip validate` first."
        )
    if not report.get("passed"):
        raise PipelineError(
            f"Validation report for '{manifest['run_id']}' did not pass "
            f"({report.get('n_errors')} errors)."
        )
    if report.get("dataset_fingerprint") != manifest["dataset_fingerprint"]:
        raise PipelineError(
            "Validation report fingerprint does not match the manifest. Re-run `mgip validate`."
        )


def load_tables(
    engine: Engine, tables: dict[str, pa.Table], manifest: dict[str, Any], result: LoadResult
) -> None:
    """The transactional core of the load. Raises on any problem (the transaction rolls back)."""
    with engine.begin() as conn:
        conn.exec_driver_sql("SET LOCAL lock_timeout = '60s'")
        conn.exec_driver_sql(
            "TRUNCATE TABLE " + ", ".join(f"{CORE}.{n}" for n in reversed(TABLE_ORDER))
        )
        raw = conn.connection.driver_connection
        for name in TABLE_ORDER:
            t = time.perf_counter()
            copy_arrow_table(raw, CORE, name, tables[name])  # type: ignore[arg-type]
            result.copy_seconds[name] = round(time.perf_counter() - t, 3)
            log.info(
                "copied core.%-12s %10d rows in %.2fs",
                name,
                tables[name].num_rows,
                result.copy_seconds[name],
            )

        counts = {
            # identifiers come from the fixed TABLE_ORDER contract, never from input
            n: int(conn.exec_driver_sql(f"SELECT count(*) FROM {CORE}.{n}").scalar_one())  # noqa: S608
            for n in TABLE_ORDER
        }
        mismatched = {
            n: (counts[n], manifest["row_counts"][n])
            for n in TABLE_ORDER
            if counts[n] != manifest["row_counts"][n]
        }
        if mismatched:
            raise PipelineError(f"Row counts differ from manifest (db, manifest): {mismatched}")
        result.row_counts = counts

        t = time.perf_counter()
        result.assertions = run_assertions(conn)
        result.timings["assertions"] = round(time.perf_counter() - t, 3)
        failed = {k: v for k, v in result.assertions.items() if v}
        if failed:
            raise PipelineError(f"Post-load assertions failed (violations): {failed}")


def load_run(
    run_dir: Path,
    engine: Engine,
    processed_root: Path,
    *,
    require_validation: bool = True,
    table_overrides: dict[str, pa.Table] | None = None,
) -> LoadResult:
    """Validation-gated, atomic, idempotent load into core. ``table_overrides`` is for tests."""
    t0 = time.perf_counter()
    files = verify_run_files(run_dir)
    manifest = files.manifest
    monitor = PipelineRun(engine, manifest["run_id"], "load", manifest)
    result = LoadResult(manifest["run_id"], None)
    apply_ddl(engine)  # idempotent; ops tables must exist before monitoring
    result.pipeline_run_id = monitor.start()
    try:
        if not files.ok:
            raise DataValidationError(
                "Integrity check failed: "
                + "; ".join(f"{i.name} ({i.detail})" for i in files.issues)
            )
        if require_validation:
            check_validation_gate(processed_root, manifest)

        problems = [
            p
            for n in TABLE_ORDER
            for p in check_type_mapping(TABLES[n], fetch_pg_columns(engine, CORE, n))
        ]
        if problems:
            raise PipelineError("Arrow -> PostgreSQL type mapping mismatch: " + "; ".join(problems))

        t = time.perf_counter()
        tables = {n: read_table(run_dir, manifest, n) for n in TABLE_ORDER}
        tables.update(table_overrides or {})
        result.timings["read"] = round(time.perf_counter() - t, 3)
        result.replaced = last_successful_load(engine)

        t = time.perf_counter()
        load_tables(engine, tables, manifest, result)
        result.timings["transaction"] = round(time.perf_counter() - t, 3)

        t = time.perf_counter()
        with engine.begin() as conn:
            for n in TABLE_ORDER:
                conn.exec_driver_sql(f"ANALYZE {CORE}.{n}")
            for n in TABLE_ORDER:
                result.table_bytes[n] = int(
                    conn.execute(
                        text("SELECT pg_total_relation_size(CAST(:t AS regclass))"),
                        {"t": f"{CORE}.{n}"},
                    ).scalar_one()
                )
        result.timings["analyze"] = round(time.perf_counter() - t, 3)
        result.timings["total"] = round(time.perf_counter() - t0, 3)
    except Exception as exc:
        monitor.fail(f"{type(exc).__name__}: {exc}", details={"timings": result.timings})
        log.error("load failed and was rolled back: %s", sanitize_error(str(exc))[:500])
        raise
    checks = [
        {"family": "post_load", "name": k, "severity": "error", "passed": v == 0, "violations": v}
        for k, v in result.assertions.items()
    ]
    monitor.record_checks(checks)
    monitor.succeed(
        rows_loaded=result.rows_loaded,
        row_counts=result.row_counts,
        details={
            "copy_seconds": result.copy_seconds,
            "timings": result.timings,
            "table_bytes": result.table_bytes,
            "replaced": result.replaced,
        },
    )
    return result
