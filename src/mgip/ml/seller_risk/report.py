"""Markdown report + charts for one training run. Every page and figure is labelled SYNTHETIC."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes
from sklearn.metrics import precision_recall_curve

from mgip.analytics.customer.report import INK_2, SURFACE, _save, _style
from mgip.ml.seller_risk.config import SellerRiskMlConfig
from mgip.ml.seller_risk.dataset import CATEGORICAL, FEATURES
from mgip.ml.seller_risk.pipeline import TrainResult

# Validated categorical order (dataviz palette, light): blue, orange, aqua, yellow. Aqua/yellow
# are below 3:1 on the surface, so every series has a legend entry, its own line style and a
# table with the same numbers in the report.
SERIES = {
    "logistic_regression": ("#2a78d6", "-"),
    "random_forest": ("#eb6834", "-"),
    "rule_margin_heuristic": ("#1baf7a", "--"),
    "rule_policy": ("#eda100", ":"),
}
LABEL = {
    "logistic_regression": "Logistic regression",
    "random_forest": "Random forest",
    "rule_margin_heuristic": "Rule-margin heuristic",
    "rule_policy": "Rule policy (medium = flag)",
    "majority_class": "Majority class",
}
BANNER = (
    "> **SYNTHETIC DATA.** Every number below measures how well models recover the data "
    "generator's own assumptions. It is **not** evidence of real marketplace predictive performance."
)
METRICS = (
    "pr_auc",
    "roc_auc",
    "brier",
    "ece",
    "precision",
    "recall",
    "f1",
    "balanced_accuracy",
    "tp",
    "fp",
    "fn",
    "tn",
    "threshold",
)


def _fmt(v: Any) -> str:
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return "n/a"
    if isinstance(v, (int, np.integer)) or (
        isinstance(v, float) and float(v).is_integer() and abs(v) > 1
    ):
        return f"{int(v):,}"
    return f"{float(v):.3f}"


def _table(rows: list[dict[str, Any]], cols: list[str]) -> str:
    out = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    out += [
        "| "
        + " | ".join(
            _fmt(r.get(c)) if not isinstance(r.get(c), str) else str(r.get(c)) for c in cols
        )
        + " |"
        for r in rows
    ]
    return "\n".join(out)


def _legend(ax: Axes) -> None:
    """Outside the plot area (right), so no entry covers a curve."""
    ax.legend(
        loc="upper left",
        bbox_to_anchor=(1.02, 1.0),
        frameon=False,
        fontsize=8.5,
        labelcolor=INK_2,
        handlelength=2.6,
        borderaxespad=0,
    )


def _pr_chart(result: TrainResult, path: Path) -> Path:
    y = result.data.y("test").to_numpy()
    fig, ax = plt.subplots(figsize=(10.5, 4.8))
    for name in ("logistic_regression", "random_forest", "rule_margin_heuristic"):
        color, ls = SERIES[name]
        prec, rec, _ = precision_recall_curve(y, result.scores[name]["test"])
        auc = result.metrics[name]["test"]["pr_auc"]
        ax.plot(
            rec,
            prec,
            color=color,
            linestyle=ls,
            linewidth=2,
            label=f"{LABEL[name]} (PR-AUC {auc:.2f})",
        )
    m = result.metrics["rule_policy"]["test"]
    ax.scatter(
        [m["recall"]],
        [m["precision"]],
        s=70,
        color=SERIES["rule_policy"][0],
        edgecolor=SURFACE,
        linewidth=2,
        zorder=3,
        label=f"{LABEL['rule_policy']}: P {m['precision']:.2f}, R {m['recall']:.2f}",
    )
    ax.axhline(
        float(y.mean()),
        color=INK_2,
        linewidth=1,
        linestyle=(0, (1, 3)),
        label=f"No skill: prevalence {y.mean():.2f}",
    )
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.02)
    ax.set_xlabel("Recall (share of new high-risk sellers caught)", color=INK_2, fontsize=9)
    ax.set_ylabel("Precision", color=INK_2, fontsize=9)
    _legend(ax)
    _style(
        ax,
        "Precision-recall on the test period",
        f"{len(y):,} examples, {int(y.sum())} positives; same rows for every scorer",
    )
    return _save(fig, path)


def _calibration_chart(result: TrainResult, path: Path) -> Path:
    fig, ax = plt.subplots(figsize=(6.2, 4.8))
    ax.plot(
        [0, 1], [0, 1], color=INK_2, linewidth=1, linestyle=(0, (1, 3)), label="Perfect calibration"
    )
    for name in ("logistic_regression", "random_forest"):
        color, _ = SERIES[name]
        rows = result.calibration[name]
        xs, ys = [r["mean_predicted"] for r in rows], [r["observed_rate"] for r in rows]
        ax.plot(
            xs,
            ys,
            color=color,
            linewidth=2,
            marker="o",
            markersize=6,
            markeredgecolor=SURFACE,
            label=LABEL[name],
        )
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_xlabel("Mean predicted probability (bin)", color=INK_2, fontsize=9)
    ax.set_ylabel("Observed share becoming high risk", color=INK_2, fontsize=9)
    ax.legend(loc="upper left", frameon=False, fontsize=8.5, labelcolor=INK_2)
    _style(ax, "Calibration on the test period", "Sigmoid calibration fitted on validation only")
    return _save(fig, path)


def _importance_chart(result: TrainResult, path: Path) -> Path:
    df = result.interpretation["permutation_test"][result.selected].head(10).iloc[::-1]
    fig, ax = plt.subplots(figsize=(7.2, 4.6))
    ax.barh(df["feature"], df["pr_auc_drop_mean"], color=SERIES[result.selected][0], height=0.6)
    for yv, v in enumerate(df["pr_auc_drop_mean"]):
        ax.text(v, yv, f" {v:.3f}", va="center", color=INK_2, fontsize=8)
    ax.grid(axis="x", color="#e1e0d9", linewidth=0.6)
    ax.set_xlabel("Drop in test PR-AUC when the feature is shuffled", color=INK_2, fontsize=9)
    _style(
        ax,
        "Permutation importance (selected model)",
        "Association learned on synthetic data, not a causal effect",
    )
    ax.grid(axis="y", visible=False)
    return _save(fig, path)


def build_report(
    result: TrainResult, cfg: SellerRiskMlConfig, ids: dict[str, Any] | None, out_dir: Path
) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    _pr_chart(result, out_dir / "pr_curves.png")
    _calibration_chart(result, out_dir / "calibration.png")
    _importance_chart(result, out_dir / "permutation_importance.png")
    scorers = [
        "rule_policy",
        "rule_margin_heuristic",
        "majority_class",
        "logistic_regression",
        "random_forest",
    ]
    lines = [
        "# Seller-Risk ML Report (Phase 5C)",
        "",
        BANNER,
        "",
        f"Target: probability that a seller who is **low or medium** at snapshot T enters the approved "
        f"**high** tier at any of the next {cfg.target.horizon_snapshots} monthly snapshots (89-92 days). "
        "Negatives need all horizon snapshots classified; immature and insufficient outcomes are excluded.",
        "",
        f"Selected model (validation PR-AUC): **{LABEL[result.selected]}**"
        + (
            f" `{ids['selected']}`, training run `{ids['training_run_id']}`, feature set `{ids['feature_set_id']}`."
            if ids
            else "."
        ),
        "",
        "## Periods and classes",
        "",
        _table(
            [{"split": k, **v} for k, v in result.periods.items()],
            [
                "split",
                "first_snapshot",
                "last_snapshot",
                "snapshots",
                "examples",
                "sellers",
                "positives",
                "negatives",
                "positive_rate",
                "label_horizon_end",
            ],
        ),
        "",
        "## Test metrics (same rows for every scorer; thresholds chosen on validation)",
        "",
        _table(
            [{"scorer": LABEL[s], **result.metrics[s]["test"]} for s in scorers],
            ["scorer", *METRICS],
        ),
        "",
        "Validation metrics:",
        "",
        _table(
            [{"scorer": LABEL[s], **result.metrics[s]["validation"]} for s in scorers],
            ["scorer", *METRICS],
        ),
        "",
        "PR-AUC is the headline metric: about 22% of examples are positive, so accuracy and ROC-AUC look good even "
        "for weak rankings, while PR-AUC shows precision across the recall range. Its no-skill value is the "
        "prevalence (the majority-class line). The rule policy and the majority class are not probabilistic, so "
        "their Brier/ECE only describe a 0/1 or constant score.",
        "",
        "![PR curves](pr_curves.png)",
        "",
        "## Comparison (seller-clustered bootstrap, test PR-AUC difference)",
        "",
        _table(
            [{"comparison": k, **v} for k, v in result.comparisons.items()],
            ["comparison", "point", "ci_low", "ci_high", "share_positive", "resamples_used"],
        ),
        "",
        "## Thresholds and top-k (test, selected model)",
        "",
        _table(
            result.threshold_tables[result.selected],
            ["rule", "flagged", "precision", "recall", "tp", "fp", "fn"],
        ),
        "",
        "## Calibration (test)",
        "",
        _table(
            result.calibration[result.selected], ["bin", "n", "mean_predicted", "observed_rate"]
        ),
        "",
        "![calibration](calibration.png)",
        "",
        "## Interpretability",
        "",
        "Logistic regression coefficients (standardized inputs; log-odds per SD; top 12):",
        "",
        _table(
            result.interpretation["logistic_coefficients"].head(12).to_dict("records"),
            ["feature", "coefficient", "odds_ratio_per_sd"],
        ),
        "",
        "Random forest impurity importance (top 10; biased toward high-cardinality inputs):",
        "",
        _table(
            result.interpretation["forest_importances"].head(10).to_dict("records"),
            ["feature", "impurity_importance"],
        ),
        "",
        "Permutation importance on test (drop in PR-AUC, 10 repeats):",
        "",
        "![importance](permutation_importance.png)",
        "",
        _table(
            result.interpretation["permutation_test"][result.selected].head(10).to_dict("records"),
            ["feature", "pr_auc_drop_mean", "pr_auc_drop_std"],
        ),
        "",
        "Example seller-level explanations (logistic regression; contribution = coefficient x standardized value):",
        "",
    ]
    for ex in result.interpretation["seller_examples"]:
        contribs = ", ".join(
            f"{c['feature']} {c['log_odds']:+.2f}" for c in ex["top_contributions"]
        )
        lines.append(
            f"- **{ex['case']}**: seller {ex['seller_id']} at {ex['snapshot_date']} "
            f"({ex['state_at_t']}), p = {ex['probability']:.2f}, outcome {ex['label']}. Top: {contribs}."
        )
    lines += [
        "",
        "## Feature dictionary",
        "",
        _table(
            [
                {
                    "feature": f.name,
                    "family": f.family,
                    "unit": f.unit,
                    "definition": f.definition,
                    "missing": f.missing,
                }
                for f in (*FEATURES, *CATEGORICAL)
            ],
            ["feature", "family", "unit", "definition", "missing"],
        ),
        "",
        "## Limitations",
        "",
        "- Synthetic data: seller behaviour follows generator assumptions (latent quality drives returns, "
        "handling time and ratings), so the task may be easier than in reality.",
        "- The approved tier is computed on a window lagged by the 30-day return window. Part of the future "
        "tier is therefore already ordered (not yet matured) at T, and the model partly anticipates the "
        "policy's own lag. That is legitimate (only pre-T events are used), but it inflates predictability.",
        "- Monthly examples of the same seller overlap heavily; effective sample size is far below the row "
        "count. Comparisons use a seller-clustered bootstrap for that reason.",
        "- The best logistic C lies at the edge of the pre-registered grid; the grid was not widened after "
        "the test results were seen.",
        "- Probabilities are risk estimates on synthetic data, not guarantees. Deployment would need real data, "
        "retraining and external validation.",
        "",
    ]
    path = out_dir / "seller_risk_report.md"
    path.write_text("\n".join(lines), encoding="utf-8")
    return path


def figures(out_dir: Path) -> list[Path]:
    return [out_dir / n for n in ("pr_curves.png", "calibration.png", "permutation_importance.png")]
