"""Phase 5B: return lifecycle timestamps (authorization-first process).

requested -> approved | rejected (decision, no physical receipt needed) -> received -> refunded
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import replace

import pandas as pd
import pyarrow as pa
import pytest
from pydantic import ValidationError

from mgip.generation.config import (
    LEGACY_RETURN_LIFECYCLE,
    Delay,
    GeneratorConfig,
    ReturnLifecycle,
    load_generation_config,
)
from mgip.generation.generator import GeneratedDataset, generate
from mgip.generation.quality import run_quality_checks
from mgip.generation.schema import (
    CURRENT_LIFECYCLE_VERSION,
    LEGACY_LIFECYCLE_VERSION,
    LIFECYCLE_COLUMNS,
    SCHEMA_V2_0,
    TABLES,
    contract_for,
    upgrade_table,
)
from tests.unit.generation.conftest import SMALL_PROFILE

TS = ["requested_ts", "approved_ts", "rejected_ts", "received_ts", "refunded_ts"]


def _returns(ds: GeneratedDataset) -> pd.DataFrame:
    return ds.tables["returns"]


def _with_lifecycle(cfg: GeneratorConfig, lifecycle: ReturnLifecycle | None) -> GeneratorConfig:
    returns = cfg.assumptions.returns.model_copy(update={"lifecycle": lifecycle})
    return cfg.model_copy(
        update={"assumptions": cfg.assumptions.model_copy(update={"returns": returns})}
    )


def test_all_returns_are_full_lifecycle_rows(dev_dataset: GeneratedDataset) -> None:
    r = _returns(dev_dataset)
    assert list(r.columns[-4:]) == list(LIFECYCLE_COLUMNS)
    assert (r["lifecycle_version"] == CURRENT_LIFECYCLE_VERSION).all()


def test_status_and_timestamp_combinations(dev_dataset: GeneratedDataset) -> None:
    r = _returns(dev_dataset)
    has = r[TS].notna()
    expected = {  # status -> which timestamps are set
        "requested": (True, False, False, False, False),
        "approved": (True, True, False, False, False),  # approved, awaiting the item
        "rejected": (True, False, True, False, False),  # decided without receipt
        "received": (True, True, False, True, False),  # received, awaiting refund
        "refunded": (True, True, False, True, True),
    }
    for status, pattern in expected.items():
        rows = has[r["return_status"] == status]
        assert len(rows) > 0, f"no {status} returns in DEV"
        assert (rows == list(pattern)).all(axis=None), status
    assert ((r["refund_amount"].notna()) == r["refunded_ts"].notna()).all()


def test_chronology(dev_dataset: GeneratedDataset) -> None:
    r = _returns(dev_dataset)
    for later, earlier in (
        ("approved_ts", "requested_ts"),
        ("rejected_ts", "requested_ts"),
        ("received_ts", "approved_ts"),
        ("refunded_ts", "received_ts"),
    ):
        both = r[later].notna() & r[earlier].notna()
        assert (r.loc[both, later] >= r.loc[both, earlier]).all(), later


def test_decision_delays_follow_config(dev_dataset: GeneratedDataset) -> None:
    r = _returns(dev_dataset)
    lc = dev_dataset.config.assumptions.returns.effective_lifecycle
    day = pd.Timedelta(days=1)
    decision = r["approved_ts"].fillna(r["rejected_ts"])
    d1 = ((decision - r["requested_ts"]) / day).dropna()
    d2 = ((r["received_ts"] - r["approved_ts"]) / day).dropna()
    d3 = ((r["refunded_ts"] - r["received_ts"]) / day).dropna()
    for d, delay in (
        (d1, lc.request_to_decision),
        (d2, lc.approval_to_receipt),
        (d3, lc.receipt_to_refund),
    ):
        assert d.min() >= delay.low_days - 1e-6 and d.max() <= delay.high_days + 1e-6


def test_pending_states_and_snapshot_censoring(dev_dataset: GeneratedDataset) -> None:
    r = _returns(dev_dataset)
    snap = dev_dataset.snapshot_ts
    assert (r[TS].max() <= snap).all(), "no event may be emitted after the snapshot"
    pending = r[r["return_status"].isin(["requested", "approved", "received"])]
    # In-flight states exist near the snapshot (censored lifecycles)
    assert (pending["requested_ts"] > snap - pd.Timedelta(days=14)).any()


def test_long_delays_censor_later_stages() -> None:
    """With receipt delays beyond the window, nothing is received: approvals stay pending."""
    base = load_generation_config()
    slow = ReturnLifecycle(
        request_to_decision=Delay(low_days=0.5, high_days=3.0),
        approval_to_receipt=Delay(low_days=2000.0, high_days=2001.0),
        receipt_to_refund=Delay(low_days=0.5, high_days=3.0),
    )
    r = _returns(generate("dev", seed=7, config=_with_lifecycle(base, slow), profile=SMALL_PROFILE))
    assert r["received_ts"].isna().all() and r["refunded_ts"].isna().all()
    assert set(r["return_status"]) <= {"requested", "approved", "rejected"}
    assert (r.loc[r["return_status"] == "approved", "approved_ts"].notna()).all()


def test_deterministic_and_reproducible(small_dataset: GeneratedDataset) -> None:
    again = generate("dev", seed=7, profile=SMALL_PROFILE)
    pd.testing.assert_frame_equal(_returns(small_dataset), _returns(again))


def test_legacy_config_generates_identical_data(small_dataset: GeneratedDataset) -> None:
    """A config without a lifecycle block uses the pre-0.2.0 constants: same draws, same data."""
    legacy_cfg = _with_lifecycle(load_generation_config(), None)
    legacy = generate("dev", seed=7, config=legacy_cfg, profile=SMALL_PROFILE)
    pd.testing.assert_frame_equal(_returns(small_dataset), _returns(legacy))
    assert load_generation_config().assumptions.returns.lifecycle == LEGACY_RETURN_LIFECYCLE


def test_fingerprint_omits_unset_lifecycle_and_tracks_changes() -> None:
    cfg = load_generation_config()
    legacy = _with_lifecycle(cfg, None)
    assert legacy.fingerprint() != cfg.fingerprint()  # adding the block is a config change
    changed = _with_lifecycle(
        cfg,
        LEGACY_RETURN_LIFECYCLE.model_copy(
            update={"receipt_to_refund": Delay(low_days=1.0, high_days=4.0)}
        ),
    )
    assert changed.fingerprint() != cfg.fingerprint()


def test_invalid_delay_rejected() -> None:
    with pytest.raises(ValidationError):
        Delay(low_days=3.0, high_days=1.0)
    with pytest.raises(ValidationError):
        Delay(low_days=-1.0, high_days=1.0)


def test_legacy_table_upgrade_keeps_values_and_marks_unknown() -> None:
    legacy_schema = contract_for(SCHEMA_V2_0)["returns"].arrow_schema()
    ts = pd.Timestamp("2025-01-01", tz="UTC")
    legacy = pa.table(
        {
            "return_id": [1, 2],
            "order_item_id": [10, 11],
            "requested_ts": [ts, ts],
            "return_reason": ["damaged", "size_fit"],
            "return_status": ["rejected", "refunded"],
            "refund_amount": [None, pa.scalar(5, pa.decimal128(12, 2)).as_py()],
            "received_ts": [None, ts + pd.Timedelta(days=5)],
        },
        schema=legacy_schema,
    )
    up = upgrade_table("returns", legacy, SCHEMA_V2_0)
    assert up.schema.equals(TABLES["returns"].arrow_schema())
    for col in legacy.column_names:
        assert up.column(col).equals(legacy.column(col)), col
    for col in ("approved_ts", "rejected_ts", "refunded_ts"):
        assert up.column(col).null_count == 2, "unknown timestamps stay NULL, never guessed"
    assert up.column("lifecycle_version").to_pylist() == [LEGACY_LIFECYCLE_VERSION] * 2


def _first(r: pd.DataFrame, status: str) -> object:
    return r.index[r["return_status"] == status][0]


def _both_decisions(r: pd.DataFrame) -> None:
    i = _first(r, "approved")
    r.loc[i, "rejected_ts"] = r.loc[i, "approved_ts"]


def _refund_before_receipt(r: pd.DataFrame) -> None:
    i = _first(r, "refunded")
    r.loc[i, "refunded_ts"] = r.loc[i, "received_ts"] - pd.Timedelta(hours=1)


def _pending_with_approval(r: pd.DataFrame) -> None:
    i = _first(r, "requested")
    r.loc[i, "approved_ts"] = r.loc[i, "requested_ts"]


def _legacy_row_with_dates(r: pd.DataFrame) -> None:
    r.loc[_first(r, "refunded"), "lifecycle_version"] = LEGACY_LIFECYCLE_VERSION


@pytest.mark.parametrize(
    ("check", "mutate"),
    [
        ("approval and rejection are mutually exclusive", _both_decisions),
        ("returns.refunded_ts >= received_ts", _refund_before_receipt),
        ("lifecycle timestamps match return_status", _pending_with_approval),
        ("legacy returns carry no approval/rejection/refund timestamps", _legacy_row_with_dates),
    ],
)
def test_quality_detects_lifecycle_corruption(
    small_dataset: GeneratedDataset, check: str, mutate: Callable[[pd.DataFrame], None]
) -> None:
    r = small_dataset.tables["returns"].copy()
    mutate(r)
    report = run_quality_checks(
        replace(small_dataset, tables={**small_dataset.tables, "returns": r})
    )
    failed = {c.name for c in report.failed()}
    assert check in failed, failed
