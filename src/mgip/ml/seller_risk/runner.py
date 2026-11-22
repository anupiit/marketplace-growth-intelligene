"""`mgip ml train` / `mgip ml predict` orchestration with ops.pipeline_runs monitoring."""

from __future__ import annotations

import time
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any

import pandas as pd
from sqlalchemy import Engine, text

from mgip.exceptions import PipelineError
from mgip.ml.seller_risk import registry
from mgip.ml.seller_risk.config import SellerRiskMlConfig, load_ml_config
from mgip.ml.seller_risk.dataset import INPUT_COLUMNS, assign_split, load_examples
from mgip.ml.seller_risk.pipeline import TrainResult, train
from mgip.ml.seller_risk.report import build_report
from mgip.pipeline.monitoring import PipelineRun
from mgip.pipeline.transform import load_risk_rules, resolve_loaded_run
from mgip.utils.resources import peak_memory_mb


@dataclass
class TrainOutcome:
    result: TrainResult
    ids: dict[str, Any]
    report: Path
    seconds: float
    peak_mb: float | None


def _latest_transform(engine: Engine, run_id: str) -> int:
    with engine.connect() as conn:
        row = conn.execute(
            text(
                "SELECT pipeline_run_id, run_id FROM ops.pipeline_runs WHERE command = 'transform' "
                "AND status = 'succeeded' ORDER BY pipeline_run_id DESC LIMIT 1"
            )
        ).one_or_none()
    if row is None or row.run_id != run_id:
        raise PipelineError(
            "The mart was not transformed from the loaded run. Run `mgip transform` first."
        )
    return int(row.pipeline_run_id)


def run_train(
    engine: Engine,
    raw_root: Path,
    out_dir: Path,
    cfg: SellerRiskMlConfig | None = None,
    *,
    write: bool = True,
    artifact_root: Path = registry.ARTIFACT_ROOT,
) -> TrainOutcome:
    t0 = time.perf_counter()
    cfg = cfg or load_ml_config()
    manifest = resolve_loaded_run(engine, raw_root)
    transform_run = _latest_transform(engine, manifest["run_id"])
    monitor = PipelineRun(engine, manifest["run_id"], "ml_train", manifest)
    monitor.start()
    try:
        result = train(engine, cfg, load_risk_rules())
        ids = (
            registry.register(engine, result, cfg, manifest["run_id"], transform_run, artifact_root)
            if write
            else {}
        )
        report = build_report(result, cfg, ids or None, out_dir)
        seconds = round(time.perf_counter() - t0, 2)
        monitor.succeed(
            details={
                "ids": ids,
                "periods": result.periods,
                "seconds": result.seconds,
                "total_seconds": seconds,
                "peak_memory_mb": peak_memory_mb(),
            }
        )
    except Exception as exc:
        monitor.fail(f"{type(exc).__name__}: {exc}")
        raise
    return TrainOutcome(result, ids, report, seconds, peak_memory_mb())


def run_predict(
    engine: Engine,
    raw_root: Path,
    model_version: str,
    snapshot: date | None,
    cfg: SellerRiskMlConfig | None = None,
) -> pd.DataFrame:
    """Score the population (low/medium at T) of one snapshot with a stored, hash-verified model."""
    cfg = cfg or load_ml_config()
    manifest = resolve_loaded_run(engine, raw_root)
    transform_run = _latest_transform(engine, manifest["run_id"])
    monitor = PipelineRun(engine, manifest["run_id"], "ml_predict", manifest)
    monitor.start()
    try:
        artifact = registry.load_artifact(engine, model_version)
        ex = load_examples(engine)
        day = pd.Timestamp(snapshot) if snapshot else ex["snapshot_date"].max()
        rows = ex[(ex["snapshot_date"] == day) & ex["in_population"].astype(bool)].reset_index(
            drop=True
        )
        if rows.empty:
            raise PipelineError(f"no population rows at snapshot {day.date()}")
        p = registry.predict(artifact, rows[list(INPUT_COLUMNS)])
        fsid, f_md5, l_md5 = registry.feature_set_id(ex, cfg)
        split = assign_split(rows, cfg)
        thr = float(artifact["threshold"])
        with engine.begin() as conn:
            conn.execute(
                text(
                    "INSERT INTO mart.ml_feature_sets (feature_set_id, dataset_run_id, transform_pipeline_run, "
                    "feature_schema_version, feature_columns, row_count, features_md5, labels_md5) VALUES "
                    "(:id, :run, :tr, :fsv, :cols, :n, :f, :l) ON CONFLICT (feature_set_id) DO NOTHING"
                ),
                {
                    "id": fsid,
                    "run": manifest["run_id"],
                    "tr": transform_run,
                    "fsv": cfg.feature_schema_version,
                    "cols": list(INPUT_COLUMNS),
                    "n": len(ex),
                    "f": f_md5,
                    "l": l_md5,
                },
            )
            conn.execute(
                text(
                    "DELETE FROM mart.ml_predictions WHERE model_version = :v AND snapshot_date = :d"
                ),
                {"v": model_version, "d": day.date()},
            )
            conn.execute(
                text(
                    "INSERT INTO mart.ml_predictions (model_version, feature_set_id, seller_id, snapshot_date, split, "
                    "probability, predicted_high_risk, label) VALUES (:v, :fs, :sid, :d, :sp, :p, :hr, :y)"
                ),
                [
                    {
                        "v": model_version,
                        "fs": fsid,
                        "sid": int(r.seller_id),
                        "d": day.date(),
                        "sp": str(split.iloc[k]),
                        "p": float(pi),
                        "hr": bool(pi >= thr),
                        "y": None if pd.isna(r.label) else int(r.label),
                    }
                    for k, ((_, r), pi) in enumerate(zip(rows.iterrows(), p, strict=True))
                ],
            )
        monitor.succeed(
            rows_loaded=len(rows),
            details={
                "model_version": model_version,
                "snapshot": str(day.date()),
                "feature_set_id": fsid,
            },
        )
    except Exception as exc:
        monitor.fail(f"{type(exc).__name__}: {exc}")
        raise
    return rows[["seller_id", "snapshot_date", "state_at_t"]].assign(
        probability=p, flagged=p >= thr
    )
