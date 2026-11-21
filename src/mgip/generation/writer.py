"""Deterministic Parquet + manifest writer for a generated run.

Determinism: explicit Arrow schemas, no pandas metadata, a fixed row-group size and fixed
compression. Identical data therefore produces byte-identical files, which is what the
reproducibility check compares (per-file SHA-256 and the dataset fingerprint).
"""

from __future__ import annotations

import hashlib
import json
import os
import platform
import shutil
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import faker
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

import mgip
from mgip.exceptions import DataValidationError, PipelineError
from mgip.generation.generator import GeneratedDataset
from mgip.generation.schema import MONEY, RATE, SCHEMA_VERSION, TABLE_ORDER, TABLES, TableSchema

ROW_GROUP_SIZE = 250_000
COMPRESSION = "zstd"
MANIFEST = "manifest.json"
CONFIG_SNAPSHOT = "config_snapshot.json"
TRUTH_DIR = "_truth"


def _decimal_array(values: pd.Series, dtype: pa.Decimal128Type) -> pa.Array:
    """Exact float-dollars -> decimal conversion through integer minor units."""
    arr = values.to_numpy(dtype=np.float64, na_value=np.nan)
    mask = np.isnan(arr)
    scaled = np.rint(np.nan_to_num(arr) * 10**dtype.scale).astype(np.int64)
    high = np.where(scaled < 0, -1, 0).astype(np.int64)
    buf = np.column_stack([scaled, high]).astype("<i8").tobytes()
    validity = None
    if mask.any():
        validity = pa.array(~mask).buffers()[1]
    return pa.Array.from_buffers(
        dtype, len(arr), [validity, pa.py_buffer(buf)], null_count=int(mask.sum())
    )


def _column_to_arrow(series: pd.Series, field: pa.Field) -> pa.Array:
    if pa.types.is_decimal(field.type):
        return _decimal_array(series, field.type)
    if pa.types.is_date32(field.type):
        return pa.array(series).cast(pa.date32())
    arr = pa.array(series, from_pandas=True)
    if pa.types.is_dictionary(arr.type):
        arr = arr.cast(arr.type.value_type)
    return arr.cast(field.type)


def to_arrow(df: pd.DataFrame, schema: TableSchema) -> pa.Table:
    """Convert a frame to Arrow under the declared schema, enforcing columns and nullability."""
    expected = schema.column_names
    if list(df.columns) != expected:
        raise DataValidationError(f"{schema.name}: columns {list(df.columns)} != schema {expected}")
    arrow_schema = schema.arrow_schema()
    arrays = []
    for field in arrow_schema:
        try:
            arr = _column_to_arrow(df[field.name], field)
        except (pa.ArrowInvalid, pa.ArrowTypeError, ValueError, TypeError) as exc:
            raise DataValidationError(
                f"{schema.name}.{field.name}: cannot convert to {field.type}: {exc}"
            ) from exc
        if not field.nullable and arr.null_count:
            raise DataValidationError(
                f"{schema.name}.{field.name}: {arr.null_count} NULLs in a NOT NULL column"
            )
        arrays.append(arr)
    return pa.Table.from_arrays(arrays, schema=arrow_schema)


def _write_table(table: pa.Table, path: Path) -> None:
    with pq.ParquetWriter(
        path, table.schema, compression=COMPRESSION, write_statistics=True
    ) as writer:
        for offset in range(0, max(table.num_rows, 1), ROW_GROUP_SIZE):
            writer.write_table(table.slice(offset, ROW_GROUP_SIZE))


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _truth_schema(df: pd.DataFrame) -> pa.Table:
    return pa.Table.from_pandas(df, preserve_index=False).replace_schema_metadata(None)


def default_run_id(dataset: GeneratedDataset, now: datetime | None = None) -> str:
    stamp = (now or datetime.now(UTC)).strftime("%Y%m%dT%H%M%SZ")
    return f"{stamp}_{dataset.profile_name}_s{dataset.seed}"


def write_dataset(
    dataset: GeneratedDataset,
    output_root: Path,
    run_id: str,
    extra_manifest: dict[str, Any] | None = None,
    overwrite: bool = False,
) -> Path:
    """Write all tables, truth files, a config snapshot and manifest.json atomically."""
    run_dir = output_root / run_id
    if run_dir.exists():
        if not overwrite:
            raise PipelineError(f"Run directory already exists: {run_dir} (use overwrite=True)")
        shutil.rmtree(run_dir)
    tmp_dir = output_root / f".{run_id}.tmp"
    if tmp_dir.exists():
        shutil.rmtree(tmp_dir)
    (tmp_dir / TRUTH_DIR).mkdir(parents=True)

    files: dict[str, dict[str, Any]] = {}
    try:
        for name in TABLE_ORDER:
            table = to_arrow(dataset.tables[name], TABLES[name])
            path = tmp_dir / f"{name}.parquet"
            _write_table(table, path)
            files[name] = {
                "path": path.name,
                "rows": table.num_rows,
                "bytes": path.stat().st_size,
                "sha256": _sha256(path),
            }
        truth_files: dict[str, dict[str, Any]] = {}
        for name, df in sorted(dataset.truth.items()):
            path = tmp_dir / TRUTH_DIR / f"{name}.parquet"
            _write_table(_truth_schema(df), path)
            truth_files[name] = {
                "path": f"{TRUTH_DIR}/{name}.parquet",
                "rows": len(df),
                "sha256": _sha256(path),
            }

        snapshot = {
            "generation_config": dataset.config.model_dump(mode="json"),
            "kpi_shared_definitions": dataset.catalog.shared_definitions.model_dump(mode="json"),
            "conversion_attribution": dataset.catalog.conversion_attribution.model_dump(
                mode="json"
            ),
        }
        snap_path = tmp_dir / CONFIG_SNAPSHOT
        snap_path.write_text(json.dumps(snapshot, indent=2, sort_keys=True), encoding="utf-8")

        fingerprint = hashlib.sha256(
            "".join(f"{n}:{files[n]['sha256']}" for n in TABLE_ORDER).encode()
        ).hexdigest()
        manifest: dict[str, Any] = {
            "run_id": run_id,
            "schema_version": SCHEMA_VERSION,
            "generator_version": mgip.__version__,
            "profile": dataset.profile_name,
            "profile_volumes": dataset.profile.model_dump(),
            "seed": dataset.seed,
            "config_hash": dataset.config.fingerprint(),
            "config_snapshot": CONFIG_SNAPSHOT,
            "kpi_catalog_version": dataset.catalog.version,
            "generated_at": datetime.now(UTC).isoformat(timespec="seconds"),
            "time_window": {
                "start": str(dataset.config.time_window.start_date),
                "end": str(dataset.config.time_window.end_date),
                "snapshot_ts": dataset.snapshot_ts.isoformat(),
            },
            "row_counts": {n: files[n]["rows"] for n in TABLE_ORDER},
            "files": files,
            "truth_files": truth_files,
            "truth_files_note": (
                "Latent generator variables for evaluation only. "
                "Never load into core or use as features."
            ),
            "dataset_fingerprint": fingerprint,
            "money_type": str(MONEY),
            "rate_type": str(RATE),
            "environment": {
                "python": platform.python_version(),
                "numpy": np.__version__,
                "pandas": pd.__version__,
                "pyarrow": pa.__version__,
                "faker": faker.VERSION,
            },
            "timings_seconds": dataset.timings,
        }
        if extra_manifest:
            manifest.update(extra_manifest)
        (tmp_dir / MANIFEST).write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        os.replace(tmp_dir, run_dir)
    except Exception:
        shutil.rmtree(tmp_dir, ignore_errors=True)
        raise
    return run_dir


def update_manifest(run_dir: Path, updates: dict[str, Any]) -> None:
    path = run_dir / MANIFEST
    manifest = json.loads(path.read_text(encoding="utf-8"))
    manifest.update(updates)
    path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
