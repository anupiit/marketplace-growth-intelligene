"""Persistence: feature sets, training runs, model versions, metrics, predictions, artifacts.

Identifiers are content-derived (re-running on identical inputs reproduces the same ids and
replaces its own rows). Artifacts are joblib files under ``models/seller_risk/``; the SHA-256 is
recorded and verified before any load (only artifacts written by this registry are loaded).
"""

from __future__ import annotations

import hashlib
import json
import platform
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import scipy
import sklearn
from sqlalchemy import Connection, Engine, text

import mgip
from mgip.config.settings import PROJECT_ROOT
from mgip.exceptions import PipelineError
from mgip.ml.seller_risk.config import SellerRiskMlConfig
from mgip.ml.seller_risk.dataset import INPUT_COLUMNS, assign_split, frame_md5
from mgip.ml.seller_risk.models import FittedModel
from mgip.ml.seller_risk.pipeline import TrainResult

ARTIFACT_ROOT = PROJECT_ROOT / "models" / "seller_risk"
TARGET_DEFINITION = (
    "P(approved rule tier = 'high' at any of the next {h} monthly snapshots | tier at T in {pop}); "
    "negatives require all {h} snapshots classified; immature and insufficient outcomes excluded"
)
SHORT = {"logistic_regression": "lr", "random_forest": "rf"}


def library_versions() -> dict[str, str]:
    return {
        "python": platform.python_version(),
        "scikit-learn": sklearn.__version__,
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "scipy": scipy.__version__,
        "joblib": joblib.__version__,
        "mgip": mgip.__version__,
    }


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def feature_set_id(examples: pd.DataFrame, cfg: SellerRiskMlConfig) -> tuple[str, str, str]:
    labels = examples[
        ["seller_id", "snapshot_date", "state_at_t", "outcome", "in_population", "label"]
    ]
    feats = examples.drop(
        columns=["state_at_t", "outcome", "in_population", "label", "horizon_end"]
    )
    f_md5, l_md5 = frame_md5(feats), frame_md5(labels)
    fsid = hashlib.sha256(f"{cfg.feature_schema_version}|{f_md5}|{l_md5}".encode()).hexdigest()[:24]
    return fsid, f_md5, l_md5


def run_id(fsid: str, cfg: SellerRiskMlConfig) -> str:
    return hashlib.sha256(
        f"{fsid}|{cfg.fingerprint()}|{cfg.models.random_seed}".encode()
    ).hexdigest()[:16]


def model_version(training_run_id: str, name: str) -> str:
    return f"srm-{SHORT[name]}-{training_run_id}"


def _stored_path(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(PROJECT_ROOT.resolve())).replace("\\", "/")
    except ValueError:
        return str(path.resolve())


def _resolve(stored: str) -> Path:
    p = Path(stored)
    return p if p.is_absolute() else PROJECT_ROOT / p


def load_verified(path: Path, sha256: str) -> dict[str, Any]:
    """Load an artifact only if its bytes match the recorded SHA-256 and the feature schema."""
    if not path.is_file() or _sha256(path) != sha256:
        raise PipelineError(f"artifact {path} is missing or its SHA-256 does not match")
    artifact: dict[str, Any] = joblib.load(path)  # own artifact, hash verified above
    if artifact["input_columns"] != list(INPUT_COLUMNS):
        raise PipelineError(f"{path}: feature schema differs from the current INPUT_COLUMNS")
    return artifact


def save_artifact(
    model: FittedModel,
    version: str,
    threshold: float,
    meta: dict[str, Any],
    root: Path = ARTIFACT_ROOT,
) -> tuple[str, str]:
    folder = root / version
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / "model.joblib"
    joblib.dump(
        {
            "name": model.name,
            "params": model.params,
            "estimator": model.estimator,
            "calibrated": model.calibrated,
            "threshold": threshold,
            "input_columns": list(INPUT_COLUMNS),
            **meta,
        },
        path,
        compress=3,
    )
    sha = _sha256(path)
    (folder / "metadata.json").write_text(
        json.dumps(
            {
                **meta,
                "model_version": version,
                "sha256": sha,
                "threshold": threshold,
                "params": model.params,
            },
            indent=2,
            default=str,
        ),
        encoding="utf-8",
    )
    return _stored_path(path), sha


def load_artifact(engine: Engine, version: str) -> dict[str, Any]:
    with engine.connect() as conn:
        row = conn.execute(
            text(
                "SELECT artifact_path, artifact_sha256 FROM mart.ml_model_versions "
                "WHERE model_version = :v"
            ),
            {"v": version},
        ).one_or_none()
    if row is None:
        raise PipelineError(f"unknown model version {version}")
    return load_verified(_resolve(row.artifact_path), row.artifact_sha256)


def predict(artifact: dict[str, Any], X: pd.DataFrame) -> np.ndarray:
    model = artifact["calibrated"] if artifact["calibrated"] is not None else artifact["estimator"]
    proba: np.ndarray = model.predict_proba(X[artifact["input_columns"]])[:, 1]
    return proba


def _json(v: Any) -> Any:
    return json.loads(json.dumps(v, default=str))


def register(
    engine: Engine,
    result: TrainResult,
    cfg: SellerRiskMlConfig,
    dataset_run: str,
    transform_run: int | None,
    artifact_root: Path = ARTIFACT_ROOT,
) -> dict[str, Any]:
    """Write everything for one training run in ONE transaction; returns the ids."""
    ex = result.examples
    fsid, f_md5, l_md5 = feature_set_id(ex, cfg)
    trid = run_id(fsid, cfg)
    versions = {m.name: model_version(trid, m.name) for m in result.models}
    meta = {
        "training_run_id": trid,
        "feature_set_id": fsid,
        "feature_schema_version": cfg.feature_schema_version,
        "ml_config_hash": cfg.fingerprint(),
        "random_seed": cfg.models.random_seed,
        "dataset_run_id": dataset_run,
        "library_versions": library_versions(),
    }
    artifacts = {
        m.name: save_artifact(m, versions[m.name], result.thresholds[m.name], meta, artifact_root)
        for m in result.models
    }
    split = assign_split(ex, cfg)
    pop = ex["in_population"].astype(bool)
    with engine.begin() as conn:
        _delete_run(conn, trid)
        conn.execute(
            text(
                "INSERT INTO mart.ml_feature_sets (feature_set_id, dataset_run_id, transform_pipeline_run, "
                "feature_schema_version, feature_columns, row_count, features_md5, labels_md5) VALUES "
                "(:id, :run, :tr, :fsv, :cols, :n, :f, :l) ON CONFLICT (feature_set_id) DO NOTHING"
            ),
            {
                "id": fsid,
                "run": dataset_run,
                "tr": transform_run,
                "fsv": cfg.feature_schema_version,
                "cols": list(INPUT_COLUMNS),
                "n": len(ex),
                "f": f_md5,
                "l": l_md5,
            },
        )
        s = cfg.split
        conn.execute(
            text(
                "INSERT INTO mart.ml_training_runs (training_run_id, feature_set_id, ml_config_hash, random_seed, "
                "target_definition, train_first, train_last, validation_first, validation_last, test_first, "
                "test_last, split_summary, library_versions, seconds, selected_model_version) VALUES (:id, :fs, "
                ":h, :seed, :td, :a, :b, :c, :d, :e, :f, CAST(:ss AS jsonb), CAST(:lv AS jsonb), "
                "CAST(:sec AS jsonb), :sel)"
            ),
            {
                "id": trid,
                "fs": fsid,
                "h": cfg.fingerprint(),
                "seed": cfg.models.random_seed,
                "td": TARGET_DEFINITION.format(
                    h=cfg.target.horizon_snapshots, pop=list(cfg.target.population_states)
                ),
                "a": s.train.first,
                "b": s.train.last,
                "c": s.validation.first,
                "d": s.validation.last,
                "e": s.test.first,
                "f": s.test.last,
                "ss": json.dumps(result.periods),
                "lv": json.dumps(library_versions()),
                "sec": json.dumps(result.seconds),
                "sel": versions[result.selected],
            },
        )
        for m in result.models:
            path, sha = artifacts[m.name]
            conn.execute(
                text(
                    "INSERT INTO mart.ml_model_versions (model_version, training_run_id, model_name, is_selected, "
                    "params, calibration, decision_threshold, artifact_path, artifact_sha256) VALUES (:v, :r, :n, "
                    ":sel, CAST(:p AS jsonb), :cal, :thr, :path, :sha)"
                ),
                {
                    "v": versions[m.name],
                    "r": trid,
                    "n": m.name,
                    "sel": m.name == result.selected,
                    "p": json.dumps(
                        _json(
                            {
                                "chosen": m.params,
                                "grid": m.grid,
                                "sklearn": m.estimator.named_steps["model"].get_params(),
                            }
                        )
                    ),
                    "cal": cfg.models.calibration,
                    "thr": result.thresholds[m.name],
                    "path": path,
                    "sha": sha,
                },
            )
        metric_rows = [
            {"r": trid, "s": scorer, "sp": sp, "m": k, "v": None if v is None else float(v)}
            for scorer, by_split in result.metrics.items()
            for sp, mm in by_split.items()
            for k, v in mm.items()
        ]
        conn.execute(
            text(
                "INSERT INTO mart.ml_evaluation_metrics (training_run_id, scorer, split, metric, value) "
                "VALUES (:r, :s, :sp, :m, :v)"
            ),
            metric_rows,
        )
        rows = ex[pop]
        pop_split = [str(v) for v in split[pop]]  # aligned with rows, by position
        for m in result.models:
            p = m.predict_proba(rows[list(INPUT_COLUMNS)])
            thr = result.thresholds[m.name]
            conn.execute(
                text(
                    "INSERT INTO mart.ml_predictions (model_version, feature_set_id, seller_id, snapshot_date, split, "
                    "probability, predicted_high_risk, label) VALUES (:v, :fs, :sid, :d, :sp, :p, :hr, :y)"
                ),
                [
                    {
                        "v": versions[m.name],
                        "fs": fsid,
                        "sid": int(r.seller_id),
                        "d": r.snapshot_date.date(),
                        "sp": pop_split[k],
                        "p": float(pi),
                        "hr": bool(pi >= thr),
                        "y": None if pd.isna(r.label) else int(r.label),
                    }
                    for k, ((_, r), pi) in enumerate(zip(rows.iterrows(), p, strict=True))
                ],
            )
    return {
        "feature_set_id": fsid,
        "training_run_id": trid,
        "model_versions": versions,
        "selected": versions[result.selected],
        "artifacts": artifacts,
    }


def _delete_run(conn: Connection, trid: str) -> None:
    """Idempotent re-registration of the same run id (same inputs, config and seed)."""
    conn.execute(
        text(
            "DELETE FROM mart.ml_predictions WHERE model_version IN "
            "(SELECT model_version FROM mart.ml_model_versions WHERE training_run_id = :r)"
        ),
        {"r": trid},
    )
    conn.execute(
        text("DELETE FROM mart.ml_evaluation_metrics WHERE training_run_id = :r"), {"r": trid}
    )
    conn.execute(text("DELETE FROM mart.ml_model_versions WHERE training_run_id = :r"), {"r": trid})
    conn.execute(text("DELETE FROM mart.ml_training_runs WHERE training_run_id = :r"), {"r": trid})
