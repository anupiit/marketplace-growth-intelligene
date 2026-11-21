"""Helpers to build small generated runs and deliberately corrupted copies of them."""

from __future__ import annotations

import hashlib
import json
import shutil
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq

from mgip.generation.config import Profile
from mgip.generation.generator import generate
from mgip.generation.schema import TABLE_ORDER
from mgip.generation.writer import COMPRESSION, MANIFEST, write_dataset
from mgip.validation.reader import sha256_file

SMALL_PROFILE = Profile(
    target_orders=1500, customers=600, sellers=40, products=300, target_session_conversion_rate=0.04
)


def make_run(root: Path, run_id: str = "small_s7", seed: int = 7) -> Path:
    return write_dataset(generate("dev", seed=seed, profile=SMALL_PROFILE), root, run_id)


def read_manifest(run_dir: Path) -> dict[str, Any]:
    data: dict[str, Any] = json.loads((run_dir / MANIFEST).read_text(encoding="utf-8"))
    return data


def refresh_manifest(run_dir: Path) -> None:
    """Recompute hashes and fingerprint, like a buggy producer that writes bad data consistently."""
    m = read_manifest(run_dir)
    for name in TABLE_ORDER:
        path = run_dir / m["files"][name]["path"]
        m["files"][name]["sha256"] = sha256_file(path)
        m["row_counts"][name] = m["files"][name]["rows"] = pq.read_metadata(path).num_rows
    m["dataset_fingerprint"] = hashlib.sha256(
        "".join(f"{n}:{m['files'][n]['sha256']}" for n in TABLE_ORDER).encode()
    ).hexdigest()
    (run_dir / MANIFEST).write_text(json.dumps(m, indent=2), encoding="utf-8")


def copy_run(src: Path, dst_root: Path, run_id: str) -> Path:
    dst = dst_root / run_id
    shutil.copytree(src, dst)
    m = read_manifest(dst)
    m["run_id"] = run_id
    (dst / MANIFEST).write_text(json.dumps(m, indent=2), encoding="utf-8")
    return dst


def set_values(table: pa.Table, column: str, updates: dict[int, Any]) -> pa.Table:
    """Replace values at row positions, keeping the column's Arrow type."""
    idx = table.schema.get_field_index(column)
    values = table.column(column).to_pylist()
    for row, value in updates.items():
        values[row] = value
    return table.set_column(
        idx, table.schema.field(idx), pa.array(values, type=table.schema.field(idx).type)
    )


def rewrite_table(
    run_dir: Path, name: str, fn: Callable[[pa.Table], pa.Table], refresh: bool = True
) -> None:
    path = run_dir / f"{name}.parquet"
    table = fn(pq.read_table(path))
    pq.write_table(table, path, compression=COMPRESSION)
    if refresh:
        refresh_manifest(run_dir)


def corrupt(
    src: Path,
    dst_root: Path,
    run_id: str,
    name: str,
    fn: Callable[[pa.Table], pa.Table],
    refresh: bool = True,
) -> Path:
    run = copy_run(src, dst_root, run_id)
    rewrite_table(run, name, fn, refresh=refresh)
    return run
