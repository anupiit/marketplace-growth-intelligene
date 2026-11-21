from __future__ import annotations

import json
from decimal import Decimal
from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from mgip.exceptions import DataValidationError, PipelineError
from mgip.generation.generator import GeneratedDataset, generate
from mgip.generation.schema import MONEY, SCHEMA_VERSION, TABLE_ORDER, TABLES, TS
from mgip.generation.writer import MANIFEST, to_arrow, write_dataset

from .conftest import SMALL_PROFILE


def test_same_seed_produces_identical_frames(small_dataset: GeneratedDataset) -> None:
    again = generate("dev", seed=7, profile=SMALL_PROFILE)
    for name in TABLE_ORDER:
        pd.testing.assert_frame_equal(
            small_dataset.tables[name], again.tables[name], check_exact=True
        )
    for name in small_dataset.truth:
        pd.testing.assert_frame_equal(
            small_dataset.truth[name], again.truth[name], check_exact=True
        )


def test_different_seed_produces_different_data(small_dataset: GeneratedDataset) -> None:
    other = generate("dev", seed=8, profile=SMALL_PROFILE)
    assert not small_dataset.tables["orders"].equals(other.tables["orders"])


def test_written_files_are_byte_identical_across_runs(
    small_dataset: GeneratedDataset, tmp_path: Path
) -> None:
    a = write_dataset(small_dataset, tmp_path, "run_a")
    b = write_dataset(generate("dev", seed=7, profile=SMALL_PROFILE), tmp_path, "run_b")
    ma = json.loads((a / MANIFEST).read_text(encoding="utf-8"))
    mb = json.loads((b / MANIFEST).read_text(encoding="utf-8"))
    assert ma["dataset_fingerprint"] == mb["dataset_fingerprint"]
    assert {k: v["sha256"] for k, v in ma["files"].items()} == {
        k: v["sha256"] for k, v in mb["files"].items()
    }


def test_manifest_contents(small_dataset: GeneratedDataset, tmp_path: Path) -> None:
    run = write_dataset(small_dataset, tmp_path, "run_m")
    m = json.loads((run / MANIFEST).read_text(encoding="utf-8"))
    for key in (
        "run_id",
        "schema_version",
        "profile",
        "seed",
        "config_hash",
        "config_snapshot",
        "generated_at",
        "row_counts",
        "files",
        "dataset_fingerprint",
        "environment",
        "time_window",
    ):
        assert key in m, key
    assert m["schema_version"] == SCHEMA_VERSION and m["seed"] == 7 and m["profile"] == "dev"
    assert m["row_counts"] == small_dataset.row_counts
    assert (run / m["config_snapshot"]).exists()
    assert set(m["files"]) == set(TABLE_ORDER)
    assert all((run / f["path"]).exists() for f in m["truth_files"].values())
    assert not list(tmp_path.glob(".*.tmp"))  # atomic write leaves no temp dir


def test_parquet_types_and_values_round_trip(
    small_dataset: GeneratedDataset, tmp_path: Path
) -> None:
    run = write_dataset(small_dataset, tmp_path, "run_t")
    items = pq.read_table(run / "order_items.parquet")
    assert items.schema.field("line_total").type == MONEY
    assert pq.read_table(run / "orders.parquet").schema.field("order_ts").type == TS
    assert (
        pq.read_table(run / "shipments.parquet").schema.field("promised_delivery_date").type
        == pa.date32()
    )
    first = items.column("line_total")[0].as_py()
    assert isinstance(first, Decimal)
    assert first == Decimal(
        str(small_dataset.tables["order_items"]["line_total"].iloc[0])
    ).quantize(Decimal("0.01"))
    returns = pq.read_table(run / "returns.parquet")
    assert (
        returns.column("refund_amount").null_count
        == small_dataset.tables["returns"]["refund_amount"].isna().sum()
    )
    assert (
        pq.read_schema(run / "orders.parquet").metadata is None
    )  # no pandas metadata -> deterministic


def test_not_null_violation_is_rejected(small_dataset: GeneratedDataset) -> None:
    df = small_dataset.tables["orders"].copy()
    df.loc[df.index[0], "customer_id"] = None
    with pytest.raises(DataValidationError, match="NOT NULL"):
        to_arrow(df, TABLES["orders"])


def test_column_mismatch_is_rejected(small_dataset: GeneratedDataset) -> None:
    with pytest.raises(DataValidationError, match="columns"):
        to_arrow(small_dataset.tables["orders"].drop(columns=["currency"]), TABLES["orders"])


def test_existing_run_is_not_overwritten(small_dataset: GeneratedDataset, tmp_path: Path) -> None:
    write_dataset(small_dataset, tmp_path, "run_x")
    with pytest.raises(PipelineError, match="already exists"):
        write_dataset(small_dataset, tmp_path, "run_x")
    write_dataset(small_dataset, tmp_path, "run_x", overwrite=True)
