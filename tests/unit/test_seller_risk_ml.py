"""Phase 5C seller-risk ML: config, schema, labels, split, models, metrics, artifacts (no DB)."""

from __future__ import annotations

import re
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from pydantic import ValidationError

from mgip.analytics import kpi_reference as kref
from mgip.analytics.kpi_catalog import load_kpi_catalog
from mgip.config.settings import PROJECT_ROOT
from mgip.exceptions import PipelineError
from mgip.ml.seller_risk import evaluate as ev
from mgip.ml.seller_risk import registry
from mgip.ml.seller_risk.config import SellerRiskMlConfig, add_months, load_ml_config
from mgip.ml.seller_risk.dataset import (
    AUXILIARY,
    CATEGORICAL_NAMES,
    EXCLUDED,
    INPUT_COLUMNS,
    NUMERIC,
    assign_split,
    check_split,
)
from mgip.ml.seller_risk.models import (
    FittedModel,
    logistic,
    majority_baseline,
    rule_baseline,
    rule_margin_baseline,
)
from mgip.ml.seller_risk.reference import RefInputs, compute_labels
from mgip.pipeline.transform import load_risk_rules

CFG = load_ml_config()


def _cfg(**split: dict[str, str]) -> SellerRiskMlConfig:
    raw = CFG.model_dump(mode="json")
    raw["split"].update(split)
    return SellerRiskMlConfig.model_validate(raw)


# ------------------------------------------------------------------ config
def test_config_matches_approved_policy() -> None:
    rules = load_risk_rules()
    assert CFG.features.window_days == rules["window_days"] == 90
    assert CFG.target.horizon_snapshots == 3
    assert CFG.target.population_states == ("low", "medium")
    assert CFG.target.negatives_require_all_classified


def test_split_with_overlapping_label_horizon_is_rejected() -> None:
    with pytest.raises(ValidationError, match="overlaps"):
        _cfg(validation={"first": "2024-10-01", "last": "2025-04-01"})


def test_high_at_t_cannot_join_the_population() -> None:
    raw = CFG.model_dump(mode="json")
    raw["target"]["population_states"] = ["low", "medium", "high"]
    with pytest.raises(ValidationError, match="separate task"):
        SellerRiskMlConfig.model_validate(raw)


def test_add_months() -> None:
    assert add_months(date(2024, 9, 1), 3) == date(2024, 12, 1)
    assert add_months(date(2025, 11, 1), 3) == date(2026, 2, 1)


# ------------------------------------------------------------------ feature schema
def _ddl_columns(file: str, table: str) -> list[str]:
    sql = (PROJECT_ROOT / "sql" / "marts" / file).read_text(encoding="utf-8")
    body = sql[sql.index(f"CREATE TABLE mart.{table}") :].split(");", 1)[0]
    return [
        m.group(1)
        for line in body.splitlines()[1:]
        if (
            m := re.match(
                r"\s+([a-z_0-9]+)\s+(BIGINT|DATE|INTEGER|NUMERIC|TEXT|BOOLEAN|SMALLINT)", line
            )
        )
    ]


def test_feature_schema_matches_the_sql_table() -> None:
    cols = _ddl_columns("45_ml_seller_features.sql", "ml_seller_features")
    model_inputs = [c for c in cols if c not in EXCLUDED and c not in AUXILIARY]
    assert set(AUXILIARY) <= set(cols)
    assert sorted(model_inputs) == sorted(INPUT_COLUMNS), (
        "dictionary and table must list the same inputs"
    )
    assert len(set(INPUT_COLUMNS)) == len(INPUT_COLUMNS)


def test_no_identifier_label_tier_or_lifetime_field_is_a_model_input() -> None:
    forbidden = {
        "seller_id",
        "snapshot_date",
        "feature_window_start",
        "risk_tier",
        "state_at_t",
        "label",
        "outcome",
        "seller_tier",
        "active_product_count",
        "product_count",
        "is_active",
    }
    assert not forbidden & set(INPUT_COLUMNS)
    assert not any(c.startswith(("future_", "breached_")) for c in INPUT_COLUMNS)
    label_cols = _ddl_columns("46_ml_seller_labels.sql", "ml_seller_risk_labels")
    assert not set(label_cols) - {"seller_id", "snapshot_date"} & set(INPUT_COLUMNS)


def test_feature_sql_reads_no_truth_and_no_data_end_flags() -> None:
    sql = (PROJECT_ROOT / "sql" / "marts" / "45_ml_seller_features.sql").read_text(encoding="utf-8")
    body = sql[sql.index("INSERT INTO") :]
    for name in (
        "_truth",
        "is_late_handling",
        "is_on_time",
        "is_due",
        "has_return_request",
        "is_seller_fault_return",
        "seller_tier",
        "active_product_count",
        "risk_tier",
    ):
        assert name not in body, name


# ------------------------------------------------------------------ labels (reference logic)
def _labels(tiers: list[tuple[int, str, str]], end: str = "2024-07-01") -> pd.DataFrame:
    df = pd.DataFrame(tiers, columns=["seller_id", "snapshot_date", "risk_tier"])
    p = kref.RefParams(
        pd.Timestamp(end, tz="UTC"), pd.Timestamp("2023-01-01"), load_kpi_catalog(), {}
    )
    inp = RefInputs({}, pd.DataFrame(), df, pd.DataFrame())
    return compute_labels(inp, p, CFG).set_index(["seller_id", "snapshot_date"])


MONTHS = [
    "2024-01-01",
    "2024-02-01",
    "2024-03-01",
    "2024-04-01",
    "2024-05-01",
    "2024-06-01",
    "2024-07-01",
]


def _seller(sid: int, states: list[str]) -> list[tuple[int, str, str]]:
    return [(sid, m, s) for m, s in zip(MONTHS, states, strict=False)]


def test_label_states() -> None:
    lab = _labels(
        _seller(1, ["low", "low", "medium", "high", "low", "low", "low"])  # becomes high
        + _seller(2, ["medium", "low", "medium", "low", "low", "low", "low"])  # stays non-high
        + _seller(3, ["low", "insufficient_data", "low", "low", "low", "low", "low"])  # partial
        + _seller(4, ["high", "high", "high", "high", "low", "low", "low"])  # high at T
        + _seller(
            5, ["insufficient_data", "high", "low", "low", "low", "low", "low"]
        )  # low volume at T
    )
    t0 = pd.Timestamp("2024-01-01")
    r = {sid: lab.loc[(sid, t0)] for sid in range(1, 6)}
    assert (r[1]["outcome"], r[1]["label"], r[1]["first_high_snapshot"]) == (
        "positive",
        1,
        pd.Timestamp("2024-04-01"),
    )
    assert (r[2]["outcome"], r[2]["label"]) == ("negative", 0)
    assert r[3]["outcome"] == "insufficient_outcome" and pd.isna(r[3]["label"]), (
        "never a silent negative"
    )
    assert r[4]["outcome"] == "positive" and not r[4]["in_population"] and pd.isna(r[4]["label"])
    assert r[5]["outcome"] == "positive" and not r[5]["in_population"] and pd.isna(r[5]["label"])


def test_horizon_is_the_next_three_snapshots_only() -> None:
    lab = _labels(_seller(1, ["low", "low", "low", "low", "high", "low", "low"]))
    assert lab.loc[(1, pd.Timestamp("2024-01-01")), "label"] == 0  # high at T+4 is outside
    assert lab.loc[(1, pd.Timestamp("2024-02-01")), "label"] == 1  # ... and inside for T+3


def test_immature_labels_are_null() -> None:
    lab = _labels(_seller(1, ["low"] * 7))
    imm = lab[lab.index.get_level_values("snapshot_date") > pd.Timestamp("2024-04-01")]
    assert (imm["outcome"] == "immature").all() and imm["label"].isna().all()
    assert (
        lab.loc[(1, pd.Timestamp("2024-04-01")), "outcome"] == "negative"
    )  # T+3 == data end: mature


# ------------------------------------------------------------------ split
def _frames(train: list[str], val: list[str], test: list[str]) -> dict[str, pd.DataFrame]:
    def f(dates: list[str], sid: int = 1) -> pd.DataFrame:
        d = pd.to_datetime(dates)
        return pd.DataFrame(
            {
                "seller_id": sid,
                "snapshot_date": d,
                "horizon_end": [add_months(x.date(), 3) for x in d],
            }
        )

    return {"train": f(train), "validation": f(val), "test": f(test)}


def test_purged_split_accepts_the_configured_periods() -> None:
    check_split(_frames(["2024-09-01"], ["2024-12-01", "2025-04-01"], ["2025-07-01"]), CFG)


def test_split_rejects_label_window_crossing_a_boundary() -> None:
    with pytest.raises(PipelineError, match="overlaps"):
        check_split(_frames(["2024-10-01"], ["2024-12-01"], ["2025-07-01"]), CFG)


def test_assign_split_is_chronological() -> None:
    d = pd.DataFrame(
        {
            "snapshot_date": pd.to_datetime(
                [
                    "2023-06-01",
                    "2024-09-01",
                    "2024-10-01",
                    "2024-12-01",
                    "2025-05-01",
                    "2025-07-01",
                    "2025-11-01",
                ]
            )
        }
    )
    assert assign_split(d, CFG).tolist() == [
        "train",
        "train",
        "gap",
        "validation",
        "gap",
        "test",
        "unlabeled_period",
    ]


# ------------------------------------------------------------------ models
def _synthetic(n: int, seed: int) -> tuple[pd.DataFrame, pd.Series]:
    rng = np.random.default_rng(seed)
    X = pd.DataFrame(rng.normal(0.5, 0.2, (n, len(NUMERIC))).clip(0, None), columns=list(NUMERIC))
    X["main_top_category"] = rng.choice(["electronics", "fashion", None], n)
    y = pd.Series((X["fault_return_rate"] + rng.normal(0, 0.1, n) > 0.55).astype(int))
    X.loc[rng.random(n) < 0.2, "avg_rating"] = np.nan  # missing measurements
    return X[list(INPUT_COLUMNS)], y


def test_pipeline_handles_missing_values_and_unseen_categories() -> None:
    X, y = _synthetic(400, 1)
    est = logistic(CFG, 1.0).fit(X, y)
    X2 = X.head(5).copy()
    X2["main_top_category"] = "a_category_never_seen"
    X2[list(NUMERIC)] = np.nan
    p = est.predict_proba(X2)[:, 1]
    assert np.isfinite(p).all()
    names = est.named_steps["prep"].get_feature_names_out()
    assert any("missingindicator_avg_rating" in n for n in names), "missingness is explicit"


def test_training_is_reproducible() -> None:
    X, y = _synthetic(400, 2)
    a = logistic(CFG, 0.1).fit(X, y).predict_proba(X)[:, 1]
    b = logistic(CFG, 0.1).fit(X, y).predict_proba(X)[:, 1]
    np.testing.assert_array_equal(a, b)


def test_artifact_round_trip_and_tamper_detection(tmp_path: Path) -> None:
    X, y = _synthetic(300, 3)
    model = FittedModel("logistic_regression", {"C": 1.0}, logistic(CFG, 1.0).fit(X, y), None, 0.0)
    stored, sha = registry.save_artifact(model, "srm-lr-test", 0.4, {"k": "v"}, root=tmp_path)
    path = Path(stored)
    art = registry.load_verified(path, sha)
    np.testing.assert_array_equal(registry.predict(art, X), model.predict_proba(X))
    path.write_bytes(path.read_bytes() + b"x")
    with pytest.raises(PipelineError, match="SHA-256"):
        registry.load_verified(path, sha)


# ------------------------------------------------------------------ baselines and metrics
def test_baselines() -> None:
    f = pd.DataFrame(
        {
            "state_at_t": ["low", "medium"],
            "policy_defect_rate": [0.06, 0.0],
            "policy_cancellation_rate": [0.0, 0.0],
            "policy_late_handling_rate": [0.0, 0.11],
            "policy_fault_return_rate": [0.0, 0.0],
            "policy_avg_rating": [None, 4.15],
        }
    )
    assert rule_baseline(f).tolist() == [0.0, 1.0]
    m = rule_margin_baseline(f, load_risk_rules())
    assert m[0] == pytest.approx(0.5) and m[1] == pytest.approx(1.1)
    assert majority_baseline(3, 0.2).tolist() == [0.2, 0.2, 0.2]


def test_binary_metrics_hand_example() -> None:
    y = np.array([1, 1, 0, 0, 0])
    p = np.array([0.9, 0.4, 0.6, 0.2, 0.1])
    m = ev.binary_metrics(y, p, 0.5)
    assert (m["tp"], m["fp"], m["fn"], m["tn"]) == (1, 1, 1, 2)
    assert m["precision"] == 0.5 and m["recall"] == 0.5
    assert m["roc_auc"] == pytest.approx(5 / 6)
    assert m["pr_auc"] == pytest.approx((1 + 2 / 3) / 2)
    assert m["brier"] == pytest.approx(np.mean((p - y) ** 2))


def test_ece_is_zero_for_perfect_calibration() -> None:
    y = np.array([0, 1] * 50)
    assert ev.expected_calibration_error(y, np.full(100, 0.5)) == pytest.approx(0.0)


def test_threshold_and_top_k_table() -> None:
    y = np.array([1, 0, 1, 0, 0, 0, 0, 0, 0, 0])
    p = np.linspace(1, 0.1, 10)
    rows = {r["rule"]: r for r in ev.threshold_table(y, p, (0.5,), (0.2,))}
    assert rows["top 20%"]["tp"] == 1 and rows["top 20%"]["flagged"] == 2


def test_clustered_bootstrap_is_deterministic() -> None:
    rng = np.random.default_rng(0)
    sellers = np.repeat(np.arange(30), 4)
    y = rng.integers(0, 2, sellers.size)
    a, b = rng.random(sellers.size), rng.random(sellers.size)
    r1 = ev.clustered_bootstrap_diff(sellers, y, a, b, 200, 7)
    r2 = ev.clustered_bootstrap_diff(sellers, y, a, b, 200, 7)
    assert r1 == r2 and r1["ci_low"] <= r1["point"] <= r1["ci_high"]


def test_categorical_inputs_are_declared() -> None:
    assert CATEGORICAL_NAMES == ("main_top_category",)


def test_ddl_files_declare_their_migration_versions() -> None:
    from mgip.db.ddl import ddl_files, migration_version  # noqa: PLC0415

    versions = {p.name: migration_version(p.read_text(encoding="utf-8")) for p in ddl_files()}
    assert versions["001_core.sql"] is None  # idempotent, re-run every time
    assert versions["003_ops_phase4.sql"] == "ops-2-phase4"
    assert versions["005_ml_registry.sql"] == "ml-1-seller-risk-registry"
    named = [v for v in versions.values() if v]
    assert len(named) == len(set(named)), "each migration version is recorded by exactly one file"
