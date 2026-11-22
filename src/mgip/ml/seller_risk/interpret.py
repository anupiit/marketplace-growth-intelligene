"""Coefficients, impurity importances, permutation importance and per-seller explanations.
These describe associations the models learned on SYNTHETIC data; none of them is causal."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance

from mgip.ml.seller_risk.models import FittedModel


def logistic_coefficients(model: FittedModel) -> pd.DataFrame:
    prep, lr = model.estimator.named_steps["prep"], model.estimator.named_steps["model"]
    names = prep.get_feature_names_out()
    coef = lr.coef_.ravel()
    df = pd.DataFrame({"feature": names, "coefficient": coef, "odds_ratio_per_sd": np.exp(coef)})
    return df.reindex(df["coefficient"].abs().sort_values(ascending=False).index).reset_index(
        drop=True
    )


def forest_importances(model: FittedModel) -> pd.DataFrame:
    prep, rf = model.estimator.named_steps["prep"], model.estimator.named_steps["model"]
    df = pd.DataFrame(
        {"feature": prep.get_feature_names_out(), "impurity_importance": rf.feature_importances_}
    )
    return df.sort_values("impurity_importance", ascending=False).reset_index(drop=True)


def permutation(
    model: FittedModel, X: pd.DataFrame, y: pd.Series, seed: int, repeats: int = 10
) -> pd.DataFrame:
    """Drop in PR-AUC when one INPUT column is shuffled (uncalibrated model; ranking only)."""
    r = permutation_importance(
        model.estimator,
        X,
        y,
        scoring="average_precision",
        n_repeats=repeats,
        random_state=seed,
        n_jobs=1,
    )
    df = pd.DataFrame(
        {
            "feature": X.columns,
            "pr_auc_drop_mean": r.importances_mean,
            "pr_auc_drop_std": r.importances_std,
        }
    )
    return df.sort_values("pr_auc_drop_mean", ascending=False).reset_index(drop=True)


def logistic_contributions(model: FittedModel, X: pd.DataFrame) -> pd.DataFrame:
    """Per-row log-odds contribution of each transformed feature: coefficient x value."""
    prep, lr = model.estimator.named_steps["prep"], model.estimator.named_steps["model"]
    z = prep.transform(X)
    return pd.DataFrame(z * lr.coef_.ravel(), columns=prep.get_feature_names_out(), index=X.index)


def seller_explanations(
    model: FittedModel, frame: pd.DataFrame, proba: np.ndarray, threshold: float, top: int = 3
) -> list[dict[str, Any]]:
    """Three illustrative test rows: the highest-scored true positive, the lowest-scored missed
    positive (false negative) and the highest-scored false positive."""
    from mgip.ml.seller_risk.dataset import INPUT_COLUMNS  # noqa: PLC0415

    y = frame["label"].to_numpy()
    picks = []
    tp = np.flatnonzero((y == 1) & (proba >= threshold))
    fn = np.flatnonzero((y == 1) & (proba < threshold))
    fp = np.flatnonzero((y == 0) & (proba >= threshold))
    if tp.size:
        picks.append(("true positive (highest score)", tp[np.argmax(proba[tp])]))
    if fn.size:
        picks.append(("missed positive (lowest score)", fn[np.argmin(proba[fn])]))
    if fp.size:
        picks.append(("false positive (highest score)", fp[np.argmax(proba[fp])]))
    contrib = logistic_contributions(model, frame[list(INPUT_COLUMNS)])
    out = []
    for kind, i in picks:
        row = contrib.iloc[i].sort_values(key=np.abs, ascending=False).head(top)
        out.append(
            {
                "case": kind,
                "seller_id": int(frame["seller_id"].iloc[i]),
                "snapshot_date": str(pd.Timestamp(frame["snapshot_date"].iloc[i]).date()),
                "state_at_t": str(frame["state_at_t"].iloc[i]),
                "probability": round(float(proba[i]), 4),
                "label": int(y[i]),
                "top_contributions": [
                    {"feature": k, "log_odds": round(float(v), 3)} for k, v in row.items()
                ],
            }
        )
    return out
