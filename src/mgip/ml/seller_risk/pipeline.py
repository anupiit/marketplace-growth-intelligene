"""Train -> evaluate -> interpret (no database writes; see ``registry`` for persistence)."""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd
from sqlalchemy import Engine

from mgip.ml.seller_risk import evaluate as ev
from mgip.ml.seller_risk import interpret as ip
from mgip.ml.seller_risk.config import SellerRiskMlConfig
from mgip.ml.seller_risk.dataset import (
    INPUT_COLUMNS,
    SPLITS,
    SupervisedData,
    load_examples,
    period_summary,
    supervised,
)
from mgip.ml.seller_risk.models import (
    FittedModel,
    fit_models,
    majority_baseline,
    rule_baseline,
    rule_margin_baseline,
)

EVAL_SPLITS = ("validation", "test")


@dataclass
class TrainResult:
    examples: pd.DataFrame  # every seller x snapshot row (features + label metadata)
    data: SupervisedData
    models: list[FittedModel]
    selected: str  # chosen on validation PR-AUC (calibrated)
    thresholds: dict[str, float]  # per model, chosen on validation
    scores: dict[str, dict[str, np.ndarray]] = field(default_factory=dict)  # name -> split -> p
    metrics: dict[str, dict[str, dict[str, Any]]] = field(
        default_factory=dict
    )  # name -> split -> m
    threshold_tables: dict[str, list[dict[str, Any]]] = field(default_factory=dict)
    calibration: dict[str, list[dict[str, Any]]] = field(default_factory=dict)
    comparisons: dict[str, dict[str, float]] = field(default_factory=dict)
    interpretation: dict[str, Any] = field(default_factory=dict)
    outcome_counts: pd.DataFrame | None = None
    periods: dict[str, dict[str, object]] = field(default_factory=dict)
    seconds: dict[str, float] = field(default_factory=dict)

    def model(self, name: str) -> FittedModel:
        return next(m for m in self.models if m.name == name)


def train(engine: Engine, cfg: SellerRiskMlConfig, rules: dict[str, Any]) -> TrainResult:
    t0 = time.perf_counter()
    examples = load_examples(engine)
    data = supervised(examples, cfg)
    seconds = {"load": round(time.perf_counter() - t0, 2)}

    t = time.perf_counter()
    models = fit_models(
        cfg, data.X("train"), data.y("train"), data.X("validation"), data.y("validation")
    )
    seconds["fit"] = round(time.perf_counter() - t, 2)

    prevalence = float(data.y("train").mean())
    scores: dict[str, dict[str, np.ndarray]] = {}
    for s in EVAL_SPLITS:
        f = data.frames[s]
        scores.setdefault("rule_policy", {})[s] = rule_baseline(f)
        scores.setdefault("rule_margin_heuristic", {})[s] = rule_margin_baseline(f, rules)
        scores.setdefault("majority_class", {})[s] = majority_baseline(len(f), prevalence)
        for m in models:
            scores.setdefault(m.name, {})[s] = m.predict_proba(data.X(s))
            scores.setdefault(f"{m.name}_uncalibrated", {})[s] = m.predict_proba(
                data.X(s), calibrated=False
            )

    # Decision thresholds: fixed policy semantics for baselines, max-F1 on VALIDATION for scores
    yv = data.y("validation").to_numpy()
    thresholds = {"rule_policy": 0.5, "majority_class": 0.5}
    for name in scores:
        if name not in thresholds:
            thresholds[name] = ev.best_f1_threshold(yv, scores[name]["validation"])
    metrics = {
        name: {
            s: ev.binary_metrics(data.y(s).to_numpy(), p[s], thresholds[name]) for s in EVAL_SPLITS
        }
        for name, p in scores.items()
    }
    selected = max(models, key=lambda m: float(metrics[m.name]["validation"]["pr_auc"] or 0.0)).name

    yt = data.y("test").to_numpy()
    tables = {
        name: ev.threshold_table(
            yt, scores[name]["test"], cfg.models.report_thresholds, cfg.models.report_top_k_share
        )
        for name in (*(m.name for m in models), "rule_margin_heuristic")
    }
    calibration = {
        name: ev.calibration_table(yt, scores[name]["test"])
        for name in (*(m.name for m in models), *(f"{m.name}_uncalibrated" for m in models))
    }
    sellers = data.frames["test"]["seller_id"].to_numpy()
    bs = cfg.models.bootstrap
    comparisons = {
        f"{a} vs {b}": ev.clustered_bootstrap_diff(
            sellers, yt, scores[a]["test"], scores[b]["test"], bs.resamples, bs.seed
        )
        for a in (m.name for m in models)
        for b in ("rule_policy", "rule_margin_heuristic", "majority_class")
    }
    comparisons["logistic_regression vs random_forest"] = ev.clustered_bootstrap_diff(
        sellers,
        yt,
        scores["logistic_regression"]["test"],
        scores["random_forest"]["test"],
        bs.resamples,
        bs.seed,
    )

    t = time.perf_counter()
    lr, rf = (
        next(m for m in models if m.name == n) for n in ("logistic_regression", "random_forest")
    )
    seed = cfg.models.random_seed
    interpretation = {
        "logistic_coefficients": ip.logistic_coefficients(lr),
        "forest_importances": ip.forest_importances(rf),
        "permutation_validation": {
            m.name: ip.permutation(m, data.X("validation"), data.y("validation"), seed)
            for m in models
        },
        "permutation_test": {
            m.name: ip.permutation(m, data.X("test"), data.y("test"), seed) for m in models
        },
        "seller_examples": ip.seller_explanations(
            lr,
            data.frames["test"],
            scores["logistic_regression"]["test"],
            thresholds["logistic_regression"],
        ),
    }
    seconds["interpret"] = round(time.perf_counter() - t, 2)

    outcome_counts = examples.groupby(["state_at_t", "outcome"]).size().unstack(fill_value=0)
    seconds["total"] = round(time.perf_counter() - t0, 2)
    return TrainResult(
        examples,
        data,
        models,
        selected,
        thresholds,
        scores,
        metrics,
        tables,
        calibration,
        comparisons,
        interpretation,
        outcome_counts,
        period_summary({s: data.frames[s] for s in SPLITS}),
        seconds,
    )


def score_population(result: TrainResult, model_name: str) -> pd.DataFrame:
    """Probabilities for every population row (low/medium at T), labeled or not."""
    ex = result.examples
    rows = ex[ex["in_population"].astype(bool)].reset_index(drop=True)
    p = result.model(model_name).predict_proba(rows[list(INPUT_COLUMNS)])
    return rows[["seller_id", "snapshot_date", "label", "state_at_t"]].assign(probability=p)
