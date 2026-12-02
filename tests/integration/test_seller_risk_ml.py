"""Phase 5C seller-risk ML on the small fixture run (test database).

Parity with the pandas reference, point-in-time feature invariance, strict `< T` cutoff, label
states, and the train -> register -> load -> predict loop (reproducibility, traceability,
consumer permissions). A reduced model grid keeps the run fast; the logic is the production code.
"""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sqlalchemy import Engine, text
from sqlalchemy.exc import DBAPIError

from mgip.ml.seller_risk import registry
from mgip.ml.seller_risk.config import SellerRiskMlConfig, load_ml_config
from mgip.ml.seller_risk.dataset import INPUT_COLUMNS
from mgip.ml.seller_risk.runner import run_predict, run_train
from mgip.pipeline.loader import load_run
from mgip.pipeline.transform import run_transform
from tests.integration.ml_helpers import ml_mismatches

pytestmark = pytest.mark.integration


def small_cfg() -> SellerRiskMlConfig:
    raw = load_ml_config().model_dump(mode="json")
    raw["models"]["logistic_regression"]["C"] = [0.1, 1.0]
    raw["models"]["random_forest"].update(n_estimators=40, max_depth=[4], min_samples_leaf=[5])
    raw["models"]["bootstrap"]["resamples"] = 100
    return SellerRiskMlConfig.model_validate(raw)


def df(engine: Engine, q: str) -> pd.DataFrame:
    with engine.connect() as conn:
        return pd.read_sql(text(q), conn, coerce_float=False)


@pytest.fixture(scope="module")
def built(app_engine: Engine, validated_run: Path, workspace: dict[str, Path]) -> Iterator[Engine]:
    load_run(validated_run, app_engine, workspace["processed"])
    run_transform(app_engine, workspace["raw"])
    yield app_engine
    load_run(validated_run, app_engine, workspace["processed"])
    run_transform(app_engine, workspace["raw"])


@pytest.fixture
def mutable(built: Engine, validated_run: Path, workspace: dict[str, Path]) -> Iterator[Engine]:
    yield built
    load_run(validated_run, built, workspace["processed"])
    run_transform(built, workspace["raw"])


def mid_snapshot(engine: Engine) -> str:
    dates = df(engine, "SELECT DISTINCT snapshot_date FROM mart.ml_seller_features ORDER BY 1")
    return str(dates["snapshot_date"].iloc[len(dates) // 2])


# --------------------------------------------------------------------------------- parity
def test_features_and_labels_match_the_independent_reference(built: Engine) -> None:
    problems, sql = ml_mismatches(built)
    assert problems == []
    assert len(sql["ml_seller_features"]) == len(sql["ml_seller_risk_labels"]) > 0


# --------------------------------------------------------------------------------- leakage
def test_future_events_cannot_change_features_up_to_s(
    mutable: Engine, workspace: dict[str, Path]
) -> None:
    s = mid_snapshot(mutable)
    q_f = f"SELECT * FROM mart.ml_seller_features WHERE snapshot_date <= DATE '{s}' ORDER BY 2, 1"
    q_l = f"SELECT * FROM mart.ml_seller_risk_labels WHERE horizon_end <= DATE '{s}' ORDER BY 2, 1"
    q_late = f"SELECT * FROM mart.ml_seller_features WHERE snapshot_date > DATE '{s}' ORDER BY 2, 1"
    before, labels_before, late_before = df(mutable, q_f), df(mutable, q_l), df(mutable, q_late)
    p = {"s": s}
    with mutable.begin() as conn:
        for sql in (
            "DELETE FROM core.reviews WHERE review_ts >= CAST(:s AS timestamptz)",
            "DELETE FROM core.returns WHERE requested_ts >= CAST(:s AS timestamptz)",
            "UPDATE core.returns SET return_status = 'rejected', "
            "rejected_ts = CAST(:s AS timestamptz) + interval '1 hour', approved_ts = NULL, "
            "received_ts = NULL, refunded_ts = NULL, refund_amount = NULL "
            "WHERE coalesce(approved_ts, rejected_ts, CAST(:s AS timestamptz)) >= CAST(:s AS timestamptz)",
            "UPDATE core.returns SET return_status = 'approved', received_ts = NULL, refunded_ts = NULL, "
            "refund_amount = NULL WHERE approved_ts < CAST(:s AS timestamptz) "
            "AND received_ts >= CAST(:s AS timestamptz)",
            "UPDATE core.returns SET return_status = 'received', refunded_ts = NULL, refund_amount = NULL "
            "WHERE received_ts < CAST(:s AS timestamptz) AND refunded_ts >= CAST(:s AS timestamptz)",
            "UPDATE core.shipments SET shipped_ts = shipped_ts + interval '1 day', "
            "delivered_ts = delivered_ts + interval '1 day' WHERE shipped_ts >= CAST(:s AS timestamptz)",
        ):
            conn.execute(text(sql), p)
    run_transform(mutable, workspace["raw"])
    pd.testing.assert_frame_equal(before, df(mutable, q_f))
    pd.testing.assert_frame_equal(labels_before, df(mutable, q_l))  # fully observed outcomes
    assert not late_before.equals(df(mutable, q_late)), "the mutation must be visible after S"


def test_feature_cutoff_is_strictly_before_t(mutable: Engine, workspace: dict[str, Path]) -> None:
    """A review stamped exactly at T is not observable at T."""
    s = mid_snapshot(mutable)
    row = df(
        mutable,
        "SELECT v.review_id, i.seller_id FROM core.reviews v JOIN mart.fct_order_items i "
        "USING (order_item_id) WHERE i.order_ts >= DATE '"
        + s
        + "' - 90 AND i.order_ts < DATE '"
        + s
        + "' AND v.review_ts < DATE '"
        + s
        + "' AND v.review_ts >= i.delivered_ts "
        "ORDER BY v.review_id LIMIT 1",
    ).iloc[0]
    q = (
        "SELECT verified_reviews FROM mart.ml_seller_features "
        f"WHERE seller_id = {int(row.seller_id)} AND snapshot_date = DATE '{s}'"
    )
    n_before = int(df(mutable, q).iloc[0, 0])
    with mutable.begin() as conn:
        conn.execute(
            text(
                "UPDATE core.reviews SET review_ts = CAST(:s AS timestamptz) WHERE review_id = :r"
            ),
            {"s": s, "r": int(row.review_id)},
        )
    run_transform(mutable, workspace["raw"])
    assert int(df(mutable, q).iloc[0, 0]) == n_before - 1


# --------------------------------------------------------------------------------- labels
def test_label_states_are_consistent(built: Engine) -> None:
    bad = df(
        built,
        "SELECT count(*) FILTER (WHERE (horizon_end > p.snapshot_date) <> (outcome = 'immature')) a, "
        "count(*) FILTER (WHERE state_at_t IN ('high', 'insufficient_data') AND in_population) b, "
        "count(*) FILTER (WHERE outcome IN ('immature', 'insufficient_outcome') AND label IS NOT NULL) c, "
        "count(*) FILTER (WHERE outcome = 'positive' AND in_population AND label <> 1) d "
        "FROM mart.ml_seller_risk_labels CROSS JOIN mart.kpi_params p",
    ).iloc[0]
    assert bad.to_dict() == {"a": 0, "b": 0, "c": 0, "d": 0}
    # outcome agrees with the approved tiers at T+1..T+3 months
    wrong = df(
        built,
        "SELECT count(*) FROM mart.ml_seller_risk_labels l WHERE l.is_mature AND "
        "(l.outcome = 'positive') <> EXISTS (SELECT 1 FROM mart.seller_risk_rule_tiers t "
        " WHERE t.seller_id = l.seller_id AND t.risk_tier = 'high' AND t.snapshot_date > l.snapshot_date "
        " AND t.snapshot_date <= l.horizon_end)",
    ).iloc[0, 0]
    assert wrong == 0


# --------------------------------------------------------------------------------- pipeline
def test_train_register_load_predict_is_reproducible(
    built: Engine, workspace: dict[str, Path], tmp_path: Path
) -> None:
    cfg = small_cfg()
    out = run_train(
        built, workspace["raw"], tmp_path / "report", cfg, artifact_root=tmp_path / "models"
    )
    ids = out.ids
    assert (tmp_path / "report" / "seller_risk_report.md").is_file()
    runs = df(
        built,
        f"SELECT * FROM mart.ml_training_runs WHERE training_run_id = '{ids['training_run_id']}'",
    )
    assert len(runs) == 1 and runs.iloc[0]["feature_set_id"] == ids["feature_set_id"]
    assert {"python", "scikit-learn", "numpy", "pandas"} <= set(runs.iloc[0]["library_versions"])
    versions = df(
        built,
        f"SELECT * FROM mart.ml_model_versions WHERE training_run_id = '{ids['training_run_id']}'",
    )
    assert set(versions["model_name"]) == {"logistic_regression", "random_forest"}
    assert int(versions["is_selected"].sum()) == 1
    v = ids["selected"]
    stored = df(
        built,
        f"SELECT seller_id, snapshot_date, probability FROM mart.ml_predictions "
        f"WHERE model_version = '{v}' ORDER BY snapshot_date, seller_id",
    )
    assert len(stored) > 0
    # the hash-verified artifact reproduces every stored prediction
    art = registry.load_artifact(built, v)
    feats = df(
        built,
        "SELECT f.*, l.in_population FROM mart.ml_seller_features f JOIN "
        "mart.ml_seller_risk_labels l USING (seller_id, snapshot_date) WHERE l.in_population "
        "ORDER BY f.snapshot_date, f.seller_id",
    )
    x = feats[list(INPUT_COLUMNS)].copy()
    x[[c for c in INPUT_COLUMNS if c != "main_top_category"]] = x[
        [c for c in INPUT_COLUMNS if c != "main_top_category"]
    ].astype(float)
    np.testing.assert_allclose(
        registry.predict(art, x), stored["probability"].astype(float), atol=1e-12
    )
    flagged_before = df(
        built,
        f"SELECT predicted_high_risk FROM mart.ml_predictions WHERE model_version = '{v}' ORDER BY snapshot_date, seller_id",
    )["predicted_high_risk"].tolist()
    # same inputs + config + seed -> same ids and identical predictions
    again = run_train(
        built, workspace["raw"], tmp_path / "report2", cfg, artifact_root=tmp_path / "models2"
    )
    assert again.ids["training_run_id"] == ids["training_run_id"]
    stored2 = df(
        built,
        f"SELECT seller_id, snapshot_date, probability FROM mart.ml_predictions "
        f"WHERE model_version = '{v}' ORDER BY snapshot_date, seller_id",
    )
    # Reproducibility contract: identical ids, keys and decisions; probabilities equal to 1e-12
    # (multithreaded BLAS may change summation order in the last floating-point digit)
    pd.testing.assert_frame_equal(
        stored[["seller_id", "snapshot_date"]], stored2[["seller_id", "snapshot_date"]]
    )
    np.testing.assert_allclose(
        stored["probability"].astype(float),
        stored2["probability"].astype(float),
        rtol=0,
        atol=1e-12,
    )
    flags = f"SELECT predicted_high_risk FROM mart.ml_predictions WHERE model_version = '{v}' ORDER BY snapshot_date, seller_id"
    assert df(built, flags)["predicted_high_risk"].tolist() == flagged_before
    # predict the latest snapshot with the stored model
    rows = run_predict(built, workspace["raw"], v, None, cfg)
    latest = df(
        built,
        f"SELECT count(*) n, bool_and(feature_set_id = '{ids['feature_set_id']}') same_fs "
        f"FROM mart.ml_predictions WHERE model_version = '{v}' AND snapshot_date = "
        "(SELECT max(snapshot_date) FROM mart.ml_seller_features)",
    ).iloc[0]
    assert int(latest["n"]) == len(rows) and bool(latest["same_fs"])
    with built.connect() as conn:
        cmds = (
            conn.execute(
                text(
                    "SELECT DISTINCT command FROM ops.pipeline_runs WHERE command LIKE 'ml_%' "
                    "AND status = 'succeeded'"
                )
            )
            .scalars()
            .all()
        )
    assert set(cmds) == {"ml_train", "ml_predict"}


ML_REGISTRY = (
    "ml_seller_features",
    "ml_seller_risk_labels",
    "ml_predictions",
    "ml_model_versions",
    "ml_training_runs",
    "ml_evaluation_metrics",
    "ml_feature_sets",
)
WRITE_OR_CORE = (
    "DELETE FROM mart.ml_predictions",
    "SELECT 1 FROM core.returns LIMIT 1",
    "SELECT 1 FROM ops.pipeline_runs LIMIT 1",
)


def test_bi_reads_ml_outputs_but_never_writes_or_reaches_core(
    built: Engine, bi_engine: Engine
) -> None:
    with bi_engine.connect() as conn:
        for t in ML_REGISTRY:
            conn.execute(text(f"SELECT count(*) FROM mart.{t}")).scalar_one()
    for sql in WRITE_OR_CORE:
        with pytest.raises(DBAPIError), bi_engine.begin() as conn:
            conn.execute(text(sql))


def test_agent_reads_only_allowlisted_ml_views(built: Engine, agent_engine: Engine) -> None:
    """Phase 7B: the ML registry (artifact paths, hashes, features) is not granted to the agent;
    it reads model estimates only through the column-scoped bi_ml_* views."""
    with agent_engine.connect() as conn:
        conn.execute(
            text("SELECT count(seller_id), max(probability) FROM mart.bi_ml_predictions")
        ).one()
        conn.execute(text("SELECT model_version FROM mart.bi_ml_model_current")).all()
    for t in ML_REGISTRY:
        with pytest.raises(DBAPIError), agent_engine.begin() as conn:
            conn.execute(text(f"SELECT count(*) FROM mart.{t}"))
    for sql in WRITE_OR_CORE:
        with pytest.raises(DBAPIError), agent_engine.begin() as conn:
            conn.execute(text(sql))


def test_ddl_reapplies_after_ml_runs_are_recorded(built: Engine) -> None:
    """Regression: 003 must not re-run (it would reject 'ml_*' commands that 005 allows)."""
    from mgip.db.ddl import apply_ddl  # noqa: PLC0415

    with built.begin() as conn:
        conn.execute(
            text(
                "INSERT INTO ops.pipeline_runs (run_id, command, status) "
                "VALUES ('ddl-regression', 'ml_predict', 'running')"
            )
        )
    applied = apply_ddl(built)
    assert "003_ops_phase4.sql" not in applied and "005_ml_registry.sql" not in applied
    assert applied == ["001_core.sql"], "only the version-less idempotent file re-runs"
    with built.begin() as conn:
        conn.execute(text("DELETE FROM ops.pipeline_runs WHERE run_id = 'ddl-regression'"))
