"""Baselines and scikit-learn pipelines. Every fitted step (imputation, scaling, encoding, class
weights, model) learns from the training split only; hyperparameters are chosen on validation,
and calibration is fitted on validation predictions. The test split is never used for fitting."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from itertools import product
from typing import Any

import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.frozen import FrozenEstimator
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

from mgip.ml.seller_risk.config import SellerRiskMlConfig
from mgip.ml.seller_risk.dataset import CATEGORICAL_NAMES, LOG_SCALE, NUMERIC

RATING_MAX = 5.0  # stars


def _log1p(x: np.ndarray) -> np.ndarray:
    out: np.ndarray = np.asarray(np.log1p(np.clip(x, 0, None)))
    return out


def preprocessor(scale: bool) -> ColumnTransformer:
    """NULL ratios = 'no observation': median-imputed AND flagged by a missing indicator, so the
    model can tell a missing measurement from a real value (nothing is fabricated)."""
    log_cols = [c for c in NUMERIC if c in LOG_SCALE]
    lin_cols = [c for c in NUMERIC if c not in LOG_SCALE]
    num_steps: list[tuple[str, Any]] = [
        ("impute", SimpleImputer(strategy="median", add_indicator=True))
    ]
    log_steps: list[tuple[str, Any]] = [
        ("impute", SimpleImputer(strategy="median", add_indicator=True)),
        ("log1p", FunctionTransformer(_log1p, feature_names_out="one-to-one")),
    ]
    if scale:
        num_steps.append(("scale", StandardScaler()))
        log_steps.append(("scale", StandardScaler()))
    return ColumnTransformer(
        [
            ("num", Pipeline(num_steps), lin_cols),
            ("log", Pipeline(log_steps), log_cols),
            (
                "cat",
                Pipeline(
                    [
                        ("impute", SimpleImputer(strategy="constant", fill_value="none")),
                        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
                    ]
                ),
                list(CATEGORICAL_NAMES),
            ),
        ],
        verbose_feature_names_out=True,
    )


def logistic(cfg: SellerRiskMlConfig, C: float) -> Pipeline:
    lr = cfg.models.logistic_regression
    return Pipeline(
        [
            ("prep", preprocessor(scale=True)),
            (
                "model",
                LogisticRegression(
                    C=C,
                    class_weight=lr.class_weight,
                    max_iter=lr.max_iter,
                    random_state=cfg.models.random_seed,
                ),
            ),
        ]
    )


def forest(cfg: SellerRiskMlConfig, max_depth: int | None, min_samples_leaf: int) -> Pipeline:
    rf = cfg.models.random_forest
    return Pipeline(
        [
            ("prep", preprocessor(scale=False)),
            (
                "model",
                RandomForestClassifier(
                    n_estimators=rf.n_estimators,
                    max_depth=max_depth,
                    min_samples_leaf=min_samples_leaf,
                    max_features=rf.max_features,
                    class_weight=rf.class_weight,
                    random_state=cfg.models.random_seed,
                    n_jobs=1,  # single thread: bit-identical predictions
                ),
            ),
        ]
    )


@dataclass
class Candidate:
    name: str
    params: dict[str, Any]
    estimator: Pipeline
    val_pr_auc: float


@dataclass
class FittedModel:
    name: str
    params: dict[str, Any]
    estimator: Pipeline  # fitted on train
    calibrated: Any  # estimator + calibration fitted on validation
    val_pr_auc: float
    grid: list[dict[str, Any]] = field(default_factory=list)

    def predict_proba(self, X: pd.DataFrame, *, calibrated: bool = True) -> np.ndarray:
        model = self.calibrated if calibrated and self.calibrated is not None else self.estimator
        proba: np.ndarray = model.predict_proba(X)[:, 1]
        return proba


def _search(
    name: str,
    grid: list[dict[str, Any]],
    make: Any,
    X_tr: pd.DataFrame,
    y_tr: pd.Series,
    X_va: pd.DataFrame,
    y_va: pd.Series,
) -> tuple[Candidate, list[dict[str, Any]]]:
    tried, best = [], None
    for params in grid:
        est = make(**params).fit(X_tr, y_tr)
        ap = float(average_precision_score(y_va, est.predict_proba(X_va)[:, 1]))
        tried.append({**params, "val_pr_auc": round(ap, 6)})
        if best is None or ap > best.val_pr_auc + 1e-12:  # ties keep the earlier (simpler) setting
            best = Candidate(name, params, est, ap)
    if best is None:
        raise ValueError(f"{name}: empty hyperparameter grid")
    return best, tried


def fit_models(
    cfg: SellerRiskMlConfig,
    X_tr: pd.DataFrame,
    y_tr: pd.Series,
    X_va: pd.DataFrame,
    y_va: pd.Series,
) -> list[FittedModel]:
    lr_grid = [{"C": c} for c in cfg.models.logistic_regression.C]
    rf = cfg.models.random_forest
    rf_grid = [
        {"max_depth": d, "min_samples_leaf": m}
        for d, m in product(rf.max_depth, rf.min_samples_leaf)
    ]
    out = []
    for name, grid, make in (
        ("logistic_regression", lr_grid, lambda **k: logistic(cfg, **k)),
        ("random_forest", rf_grid, lambda **k: forest(cfg, **k)),
    ):
        best, tried = _search(name, grid, make, X_tr, y_tr, X_va, y_va)
        calibrated = None
        if cfg.models.calibration != "none":
            # ONE calibrator fitted on all validation predictions of the frozen (train-fitted)
            # model; ensemble=False avoids averaging per-fold calibrators
            calibrated = CalibratedClassifierCV(
                FrozenEstimator(best.estimator), method=cfg.models.calibration, ensemble=False
            ).fit(X_va, y_va)
        out.append(
            FittedModel(name, best.params, best.estimator, calibrated, best.val_pr_auc, tried)
        )
    return out


# --------------------------------------------------------------------------------- baselines
def rule_baseline(frame: pd.DataFrame) -> np.ndarray:
    """Approved policy as a predictor: 'medium' at T is flagged (1), 'low' is not (0)."""
    return (frame["state_at_t"] == "medium").to_numpy(dtype=float)


def rule_margin_baseline(frame: pd.DataFrame, rules: dict[str, Any]) -> np.ndarray:
    """Heuristic (NOT approved policy): closeness to the nearest HIGH threshold of the approved
    rule metrics at T, max over metrics. 1.0 = at a high threshold. Uses only policy_* features."""
    cols = {
        "seller_defect_rate": "policy_defect_rate",
        "seller_cancellation_rate": "policy_cancellation_rate",
        "late_handling_rate": "policy_late_handling_rate",
        "seller_fault_return_rate": "policy_fault_return_rate",
        "avg_verified_rating": "policy_avg_rating",
    }
    parts = []
    for metric, rule in rules["metrics"].items():
        v = frame[cols[metric]].astype(float)
        high = float(rule["high"])
        if rule["direction"] == "higher_is_worse":
            parts.append(v / high)
        else:  # lower rating is worse: distance from the best rating vs the high threshold
            parts.append((RATING_MAX - v) / (RATING_MAX - high))
    score = pd.concat(parts, axis=1).max(axis=1, skipna=True).fillna(0.0)
    return score.to_numpy(dtype=float)


def majority_baseline(n: int, train_prevalence: float) -> np.ndarray:
    """Always predicts the majority class (negative); its probability is the train prevalence."""
    return np.full(n, train_prevalence)


def is_finite(x: float) -> bool:
    return not (math.isnan(x) or math.isinf(x))
