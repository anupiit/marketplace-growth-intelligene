"""Command-line entry point: ``mgip <command>``. Phase 2 provides ``generate``."""

from __future__ import annotations

import json
import logging
import sys
import time
from pathlib import Path
from typing import Annotated

import typer

from mgip.config import get_settings, setup_logging
from mgip.exceptions import MgipError

app = typer.Typer(
    add_completion=False, no_args_is_help=True, help="Marketplace Growth & Intelligence Platform"
)
log = logging.getLogger("mgip.cli")


@app.callback()
def _main() -> None:
    """Marketplace Growth & Intelligence Platform."""


def _setup() -> None:
    try:
        settings = get_settings()
        setup_logging(settings.log_level, settings.log_format)
    except MgipError:
        setup_logging()  # generation does not need DB settings


@app.command()
def generate(  # noqa: PLR0917  (typer maps options to parameters)
    profile: Annotated[str, typer.Option(help="Profile from config/data_generation.yaml")] = "dev",
    seed: Annotated[int, typer.Option(help="Random seed")] = 42,
    run_id: Annotated[
        str | None, typer.Option(help="Run directory name (default: timestamp_profile_seed)")
    ] = None,
    output_dir: Annotated[Path, typer.Option(help="Root folder for runs")] = Path("data/raw"),
    overwrite: Annotated[bool, typer.Option(help="Replace an existing run directory")] = False,
    quality: Annotated[bool, typer.Option(help="Run data quality checks after generation")] = True,
) -> None:
    """Generate a reproducible synthetic marketplace dataset as Parquet + manifest.json."""
    _setup()
    # Deferred imports keep `mgip --help` fast (pandas/pyarrow load only when needed)
    from mgip.generation.generator import generate as run_generation  # noqa: PLC0415
    from mgip.generation.quality import run_quality_checks  # noqa: PLC0415
    from mgip.generation.writer import (  # noqa: PLC0415
        default_run_id,
        update_manifest,
        write_dataset,
    )
    from mgip.utils.resources import peak_memory_mb  # noqa: PLC0415

    try:
        t0 = time.perf_counter()
        dataset = run_generation(profile, seed)
        gen_seconds = time.perf_counter() - t0
        rid = run_id or default_run_id(dataset)
        t1 = time.perf_counter()
        run_dir = write_dataset(dataset, output_dir, rid, overwrite=overwrite)
        write_seconds = time.perf_counter() - t1
        log.info("wrote %s", run_dir)

        manifest_updates: dict[str, object] = {
            "generation_seconds": round(gen_seconds, 2),
            "write_seconds": round(write_seconds, 2),
        }
        passed = True
        if quality:
            t2 = time.perf_counter()
            report = run_quality_checks(dataset)
            manifest_updates["quality_seconds"] = round(time.perf_counter() - t2, 2)
            report_dict = report.to_dict()
            (run_dir / "generation_report.json").write_text(
                json.dumps(report_dict, indent=2, default=str), encoding="utf-8"
            )
            passed = report.passed
            manifest_updates["quality"] = {
                "passed": report.passed,
                "n_checks": report_dict["n_checks"],
                "n_failed": report_dict["n_failed"],
                "report": "generation_report.json",
            }
            for failure in report.failed():
                log.error(
                    "quality check failed [%s] %s: %d %s",
                    failure.category,
                    failure.name,
                    failure.violations,
                    failure.detail,
                )
        manifest_updates["peak_memory_mb"] = peak_memory_mb()
        update_manifest(run_dir, manifest_updates)

        typer.echo(f"run_dir: {run_dir}")
        for name, rows in dataset.row_counts.items():
            typer.echo(f"  {name:<12} {rows:>12,}")
        typer.echo(json.dumps(manifest_updates, indent=2))
        if not passed:
            raise typer.Exit(code=1)
    except MgipError as exc:
        log.error("%s", exc)
        raise typer.Exit(code=2) from exc


RAW_DIR = Path("data/raw")
PROCESSED_DIR = Path("data/processed")


def _engine() -> object:
    from mgip.db import get_engine  # noqa: PLC0415

    return get_engine("app")


@app.command()
def validate(
    run_id: Annotated[str, typer.Option(help="Run directory name under --raw-dir")],
    raw_dir: Annotated[Path, typer.Option(help="Root folder of generated runs")] = RAW_DIR,
    processed_dir: Annotated[
        Path, typer.Option(help="Where the validation report goes")
    ] = PROCESSED_DIR,
    record: Annotated[
        bool, typer.Option(help="Record the run and checks in ops (needs the DB)")
    ] = True,
) -> None:
    """Validate a generated run (checksums, schemas, pandera, relational/business rules)."""
    _setup()
    from mgip.pipeline.validate import validate_and_record  # noqa: PLC0415

    run_dir = raw_dir / run_id
    try:
        engine = _engine() if record else None
        result, report_path, pid = validate_and_record(run_dir, processed_dir, engine)  # type: ignore[arg-type]
    except MgipError as exc:
        log.error("%s", exc)
        raise typer.Exit(code=2) from exc
    d = result.to_dict()
    typer.echo(f"report: {report_path}")
    typer.echo(f"pipeline_run_id: {pid}")
    typer.echo(json.dumps({k: d[k] for k in ("passed", "n_checks", "n_errors", "n_warnings")}))
    for family, s in d["summary_by_family"].items():
        typer.echo(
            f"  {family:<15} passed={s['passed']:<4} errors={s['failed_error']:<3} "
            f"warnings={s['failed_warning']}"
        )
    for c in result.errors + result.warnings:
        typer.echo(f"  {c.severity.upper():<7} [{c.family}] {c.name}: {c.violations} {c.detail}")
    if not result.passed:
        raise typer.Exit(code=1)


@app.command()
def load(
    run_id: Annotated[str, typer.Option(help="Run directory name under --raw-dir")],
    raw_dir: Annotated[Path, typer.Option(help="Root folder of generated runs")] = RAW_DIR,
    processed_dir: Annotated[
        Path, typer.Option(help="Where validation reports are read from")
    ] = PROCESSED_DIR,
) -> None:
    """Load a validated run into core (single transaction, COPY, idempotent replace)."""
    _setup()
    from mgip.pipeline.loader import load_run  # noqa: PLC0415

    try:
        result = load_run(raw_dir / run_id, _engine(), processed_dir)  # type: ignore[arg-type]
    except MgipError as exc:
        log.error("load failed (rolled back): %s", exc)
        raise typer.Exit(code=1) from exc
    typer.echo(f"pipeline_run_id: {result.pipeline_run_id}")
    if result.replaced:
        typer.echo(f"replaced previous load: {result.replaced['run_id']}")
    typer.echo(f"{'table':<12} {'rows':>12} {'copy_s':>8} {'MB':>8}")
    for name, rows in result.row_counts.items():
        typer.echo(
            f"{name:<12} {rows:>12,} {result.copy_seconds[name]:>8.2f} "
            f"{result.table_bytes[name] / 2**20:>8.1f}"
        )
    typer.echo(
        f"total rows: {result.rows_loaded:,}  "
        f"total MB: {sum(result.table_bytes.values()) / 2**20:.1f}"
    )
    typer.echo(f"post-load assertions: {result.assertions}")
    typer.echo(f"timings: {result.timings}")


@app.command()
def transform(
    raw_dir: Annotated[
        Path, typer.Option(help="Root folder of generated runs (for the manifest)")
    ] = RAW_DIR,
) -> None:
    """Rebuild the mart (dims, facts, aggregates, KPI views) in one transaction."""
    _setup()
    from mgip.pipeline.transform import run_transform  # noqa: PLC0415

    try:
        result = run_transform(_engine(), raw_dir)  # type: ignore[arg-type]
    except MgipError as exc:
        log.error("transform failed (rolled back): %s", exc)
        raise typer.Exit(code=1) from exc
    typer.echo(f"pipeline_run_id: {result.pipeline_run_id}  run: {result.run_id}")
    for name, seconds in result.file_seconds.items():
        typer.echo(f"  {name:<34} {seconds:>8.2f}s")
    for name, rows in sorted(result.row_counts.items()):
        typer.echo(f"  mart.{name:<29} {rows:>12,}")
    failed = {k: v for k, v in result.assertions.items() if v}
    typer.echo(f"mart assertions: {len(result.assertions)} run, {len(failed)} failed")
    typer.echo(f"timings: {result.timings}")


@app.command()
def quality() -> None:
    """Run all core + mart SQL assertions. Exit code 1 if any fails."""
    _setup()
    from mgip.pipeline.quality import run_quality  # noqa: PLC0415

    try:
        result = run_quality(_engine())  # type: ignore[arg-type]
    except MgipError as exc:
        log.error("%s", exc)
        raise typer.Exit(code=2) from exc
    typer.echo(f"pipeline_run_id: {result.pipeline_run_id}")
    for r in result.results:
        status = "PASS" if r["passed"] else "FAIL"
        key = f"{r['family']}/{r['name']}"
        typer.echo(f"  {status} {key:<48} violations={r['violations']} {r['detail']}")
    typer.echo(
        f"{len(result.results)} assertions, {len(result.failed)} failed, "
        f"{sum(result.seconds.values()):.2f}s"
    )
    if not result.passed:
        raise typer.Exit(code=1)


analyze_app = typer.Typer(no_args_is_help=True, help="Analytical reports built from the mart")
app.add_typer(analyze_app, name="analyze")


@analyze_app.command("customers")
def analyze_customers(
    out_dir: Annotated[Path, typer.Option(help="Report output folder")] = Path("reports/customer"),
) -> None:
    """Customer analytics report (RFM segments, retention, churn, value, behaviour). SYNTHETIC."""
    _setup()
    from mgip.analytics.customer.config import load_customer_config  # noqa: PLC0415
    from mgip.analytics.customer.report import build_report  # noqa: PLC0415
    from mgip.utils.resources import peak_memory_mb  # noqa: PLC0415

    t0 = time.perf_counter()
    try:
        cfg = load_customer_config()
        coverage = cfg.coverage_report()
        result = build_report(_engine(), cfg, out_dir)  # type: ignore[arg-type]
    except MgipError as exc:
        log.error("%s", exc)
        raise typer.Exit(code=2) from exc
    typer.echo(f"segment rules cover all buyer combinations: {sum(coverage.values()):,} checked")
    typer.echo(f"report: {result.path}")
    for f in result.figures:
        typer.echo(f"figure: {f}")
    typer.echo(f"segments at snapshot: {result.facts['segments']}")
    typer.echo(f"elapsed {time.perf_counter() - t0:.1f}s, peak memory {peak_memory_mb()} MB")


ml_app = typer.Typer(no_args_is_help=True, help="Seller-risk machine learning (SYNTHETIC data)")
app.add_typer(ml_app, name="ml")


@ml_app.command("train")
def ml_train(
    out_dir: Annotated[Path, typer.Option(help="Report output folder")] = Path("reports/ml"),
    raw_dir: Annotated[Path, typer.Option(help="Root folder of generated runs")] = RAW_DIR,
) -> None:
    """Train, evaluate and register seller-risk models (chronological split, test used once)."""
    _setup()
    from mgip.ml.seller_risk.runner import run_train  # noqa: PLC0415

    try:
        out = run_train(_engine(), raw_dir, out_dir)  # type: ignore[arg-type]
    except MgipError as exc:
        log.error("%s", exc)
        raise typer.Exit(code=2) from exc
    r = out.result
    for split, s in r.periods.items():
        typer.echo(
            f"  {split:<10} {s['first_snapshot']}..{s['last_snapshot']}  "
            f"examples={s['examples']:,} positives={s['positives']} rate={s['positive_rate']}"
        )
    for name in (
        "rule_policy",
        "rule_margin_heuristic",
        "majority_class",
        "logistic_regression",
        "random_forest",
    ):
        m = r.metrics[name]["test"]
        typer.echo(
            f"  test {name:<24} PR-AUC={m['pr_auc']:.3f} "
            f"ROC-AUC={m['roc_auc']:.3f} Brier={m['brier']:.3f}"
        )
    typer.echo(f"selected (validation PR-AUC): {out.ids.get('selected', r.selected)}")
    typer.echo(f"report: {out.report}")
    typer.echo(f"elapsed {out.seconds:.1f}s, peak memory {out.peak_mb} MB  [SYNTHETIC data]")


@ml_app.command("predict")
def ml_predict(
    model_version: Annotated[
        str, typer.Option(help="Registered model version (mart.ml_model_versions)")
    ],
    snapshot: Annotated[
        str | None, typer.Option(help="Snapshot date YYYY-MM-DD (default: latest)")
    ] = None,
    raw_dir: Annotated[Path, typer.Option(help="Root folder of generated runs")] = RAW_DIR,
) -> None:
    """Score one snapshot's population with a stored, hash-verified model version."""
    _setup()
    from datetime import date  # noqa: PLC0415

    from mgip.ml.seller_risk.runner import run_predict  # noqa: PLC0415

    try:
        day = date.fromisoformat(snapshot) if snapshot else None
        rows = run_predict(_engine(), raw_dir, model_version, day)  # type: ignore[arg-type]
    except (MgipError, ValueError) as exc:
        log.error("%s", exc)
        raise typer.Exit(code=2) from exc
    typer.echo(
        f"scored {len(rows):,} sellers at {rows['snapshot_date'].iloc[0].date()}; "
        f"flagged {int(rows['flagged'].sum())}; "
        f"mean risk {rows['probability'].mean():.3f} [SYNTHETIC]"
    )


@app.command("init-db")
def init_db() -> None:
    """Apply the idempotent core + ops DDL as mgip_app."""
    _setup()
    from mgip.db.ddl import apply_ddl  # noqa: PLC0415

    try:
        applied = apply_ddl(_engine())  # type: ignore[arg-type]
    except MgipError as exc:
        log.error("%s", exc)
        raise typer.Exit(code=2) from exc
    typer.echo(f"applied: {', '.join(applied)}")


@app.command("app")
def run_app(port: int = typer.Option(8501, help="Port for the local Streamlit server")) -> None:
    """Start the MGIP Streamlit app (Phase 7F) on this machine."""
    import subprocess  # noqa: PLC0415 (only needed for this command)
    import sys  # noqa: PLC0415

    script = Path(__file__).resolve().parent / "app" / "main.py"
    raise typer.Exit(
        subprocess.call(  # noqa: S603 (fixed argument list, no shell)
            [
                sys.executable,
                "-m",
                "streamlit",
                "run",
                str(script),
                "--server.port",
                str(port),
                "--server.address",
                "127.0.0.1",
            ]
        )
    )


@app.command()
def healthcheck() -> None:
    """Verify settings, DB roles, schemas and read-only enforcement."""
    from mgip.healthcheck import main as healthcheck_main  # noqa: PLC0415

    healthcheck_main()


def main() -> None:
    app()


if __name__ == "__main__":
    sys.exit(app())
