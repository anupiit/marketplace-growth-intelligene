"""Metrics, threshold tables, calibration and the seller-clustered bootstrap comparison."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)

CAL_BINS = 10


def expected_calibration_error(y: np.ndarray, p: np.ndarray, bins: int = CAL_BINS) -> float:
    """Weighted |observed - predicted| over equal-width probability bins."""
    edges = np.linspace(0.0, 1.0, bins + 1)
    idx = np.clip(np.digitize(p, edges[1:-1]), 0, bins - 1)
    ece = 0.0
    for b in range(bins):
        m = idx == b
        if m.any():
            ece += m.mean() * abs(float(y[m].mean()) - float(p[m].mean()))
    return float(ece)


def calibration_table(y: np.ndarray, p: np.ndarray, bins: int = CAL_BINS) -> list[dict[str, Any]]:
    edges = np.linspace(0.0, 1.0, bins + 1)
    idx = np.clip(np.digitize(p, edges[1:-1]), 0, bins - 1)
    return [
        {
            "bin": f"{edges[b]:.1f}-{edges[b + 1]:.1f}",
            "n": int((idx == b).sum()),
            "mean_predicted": round(float(p[idx == b].mean()), 4),
            "observed_rate": round(float(y[idx == b].mean()), 4),
        }
        for b in range(bins)
        if (idx == b).any()
    ]


def binary_metrics(y: np.ndarray, p: np.ndarray, threshold: float) -> dict[str, float | int | None]:
    pred = (p >= threshold).astype(int)
    tn, fp, fn, tp = (int(v) for v in confusion_matrix(y, pred, labels=[0, 1]).ravel())
    ranked = len(np.unique(p)) > 1
    return {
        "threshold": float(threshold),
        "n": len(y),
        "positives": int(y.sum()),
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "precision": float(precision_score(y, pred, zero_division=0)) if tp + fp else None,
        "recall": float(recall_score(y, pred, zero_division=0)),
        "f1": float(f1_score(y, pred, zero_division=0)),
        "balanced_accuracy": float(balanced_accuracy_score(y, pred)),
        "pr_auc": float(average_precision_score(y, p)),
        "roc_auc": float(roc_auc_score(y, p)) if ranked else 0.5,
        "brier": float(brier_score_loss(y, p)),
        "ece": expected_calibration_error(y, p),
        "prevalence": float(y.mean()),
    }


def best_f1_threshold(y: np.ndarray, p: np.ndarray) -> float:
    """Threshold maximizing F1 (chosen on VALIDATION, then frozen for test)."""
    prec, rec, thr = precision_recall_curve(y, p)
    f1 = np.where(
        prec[:-1] + rec[:-1] > 0, 2 * prec[:-1] * rec[:-1] / (prec[:-1] + rec[:-1] + 1e-12), 0
    )
    return float(thr[int(np.argmax(f1))]) if thr.size else 0.5


def threshold_table(
    y: np.ndarray, p: np.ndarray, thresholds: tuple[float, ...], top_k: tuple[float, ...]
) -> list[dict[str, Any]]:
    rows = []
    for t in thresholds:
        m = binary_metrics(y, p, t)
        rows.append(
            {
                "rule": f"p >= {t:.2f}",
                "flagged": int(m["tp"] or 0) + int(m["fp"] or 0),
                "precision": m["precision"],
                "recall": m["recall"],
                "tp": m["tp"],
                "fp": m["fp"],
                "fn": m["fn"],
            }
        )
    order = np.argsort(-p, kind="stable")
    for share in top_k:
        k = max(1, round(share * len(p)))
        flag = np.zeros(len(p), dtype=bool)
        flag[order[:k]] = True
        tp = int((flag & (y == 1)).sum())
        rows.append(
            {
                "rule": f"top {share:.0%}",
                "flagged": k,
                "precision": tp / k,
                "recall": tp / max(1, int(y.sum())),
                "tp": tp,
                "fp": k - tp,
                "fn": int(y.sum()) - tp,
            }
        )
    return rows


def clustered_bootstrap_diff(
    sellers: np.ndarray,
    y: np.ndarray,
    p_a: np.ndarray,
    p_b: np.ndarray,
    resamples: int,
    seed: int,
) -> dict[str, float]:
    """PR-AUC(a) - PR-AUC(b) on the same rows, resampling SELLERS (their snapshots move together,
    because a seller's monthly examples are strongly correlated)."""
    rng = np.random.default_rng(seed)
    uniq = np.unique(sellers)
    rows_of = {s: np.flatnonzero(sellers == s) for s in uniq}
    diffs = []
    for _ in range(resamples):
        pick = rng.choice(uniq, size=uniq.size, replace=True)
        idx = np.concatenate([rows_of[s] for s in pick])
        if y[idx].min() == y[idx].max():
            continue
        diffs.append(
            average_precision_score(y[idx], p_a[idx]) - average_precision_score(y[idx], p_b[idx])
        )
    d = np.asarray(diffs)
    return {
        "point": float(average_precision_score(y, p_a) - average_precision_score(y, p_b)),
        "ci_low": float(np.quantile(d, 0.025)),
        "ci_high": float(np.quantile(d, 0.975)),
        "share_positive": float((d > 0).mean()),
        "resamples_used": int(d.size),
    }


def metrics_frame(results: dict[str, dict[str, Any]]) -> pd.DataFrame:
    return pd.DataFrame(results).T
