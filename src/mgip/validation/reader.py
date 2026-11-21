"""Typed, verified reading of a generated run (Arrow first, pandas only as a typed view).

* SHA-256 of every file is checked against manifest.json before any file is parsed.
* Each Parquet schema must match the contract in ``mgip.generation.schema`` exactly
  (names, order, Arrow types, nullability). A run is checked against the contract of its own
  manifest schema_version (SUPPORTED_SCHEMA_VERSIONS). An older run is then upgraded additively
  (``upgrade_table``): 2.0.0 returns get NULL lifecycle timestamps (unknown, never guessed) and
  lifecycle_version = 1.
* The Arrow tables are what gets loaded. The pandas view used for validation keeps:
    - non-null integers as int64/int16 (numpy), nullable integers as ``Int64`` (never float64);
    - money as ``ArrowDtype(decimal128)`` (exact, never float);
    - timestamps as ``datetime64[us, UTC]``; dates as ``datetime64``.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from mgip.exceptions import DataValidationError
from mgip.generation.schema import (
    SCHEMA_VERSION,
    SUPPORTED_SCHEMA_VERSIONS,
    TABLE_ORDER,
    TableSchema,
    contract_for,
    upgrade_table,
)
from mgip.generation.writer import MANIFEST


@dataclass
class IntegrityIssue:
    name: str
    detail: str


@dataclass
class RunFiles:
    run_dir: Path
    manifest: dict[str, Any]
    issues: list[IntegrityIssue] = field(default_factory=list)
    passed_checks: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.issues


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_manifest(run_dir: Path) -> dict[str, Any]:
    path = run_dir / MANIFEST
    if not path.is_file():
        raise DataValidationError(f"manifest.json not found in {run_dir}")
    try:
        manifest: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise DataValidationError(f"manifest.json is not valid JSON: {exc}") from exc
    for key in (
        "run_id",
        "schema_version",
        "files",
        "row_counts",
        "dataset_fingerprint",
        "seed",
        "profile",
    ):
        if key not in manifest:
            raise DataValidationError(f"manifest.json is missing '{key}'")
    return manifest


def verify_run_files(run_dir: Path) -> RunFiles:
    """Checksums, schema version, row counts and Parquet schemas. Nothing is repaired."""
    run = RunFiles(run_dir, load_manifest(run_dir))
    m = run.manifest

    def check(name: str, ok: bool, detail: str = "") -> None:
        (run.passed_checks.append(name) if ok else run.issues.append(IntegrityIssue(name, detail)))

    check(
        "manifest.schema_version is a supported contract",
        m["schema_version"] in SUPPORTED_SCHEMA_VERSIONS,
        f"{m['schema_version']} not in {SUPPORTED_SCHEMA_VERSIONS} (current {SCHEMA_VERSION})",
    )
    if not run.ok:
        return run
    contract = contract_for(m["schema_version"])
    check(
        "manifest lists exactly the contract tables",
        set(m["files"]) == set(TABLE_ORDER),
        f"{sorted(m['files'])}",
    )
    expected_fp = hashlib.sha256(
        "".join(f"{n}:{m['files'][n]['sha256']}" for n in TABLE_ORDER if n in m["files"]).encode()
    ).hexdigest()
    check("dataset_fingerprint matches file hashes", expected_fp == m["dataset_fingerprint"])

    entries = [(n, m["files"][n]) for n in TABLE_ORDER if n in m["files"]]
    entries += [(f"_truth/{n}", f) for n, f in m.get("truth_files", {}).items()]
    for name, entry in entries:
        path = run_dir / entry["path"]
        if not path.is_file():
            check(f"{name}: file exists", False, str(path))
            continue
        actual = sha256_file(path)
        check(
            f"{name}: sha256 matches manifest",
            actual == entry["sha256"],
            f"expected {entry['sha256'][:12]}..., got {actual[:12]}...",
        )

    if run.ok:  # only parse files whose bytes are verified
        for name in TABLE_ORDER:
            path = run_dir / m["files"][name]["path"]
            meta = pq.read_metadata(path)
            check(
                f"{name}: row count matches manifest",
                meta.num_rows == m["row_counts"][name],
                f"parquet={meta.num_rows} manifest={m['row_counts'][name]}",
            )
            problems = schema_problems(pq.read_schema(path), contract[name])
            check(f"{name}: Parquet schema matches contract", not problems, "; ".join(problems))
    return run


def schema_problems(actual: pa.Schema, contract: TableSchema) -> list[str]:
    expected = contract.arrow_schema()
    problems: list[str] = []
    if actual.names != expected.names:
        return [f"columns {actual.names} != {expected.names}"]
    for a, e in zip(actual, expected, strict=True):
        if not a.type.equals(e.type):
            problems.append(f"{a.name}: type {a.type} != {e.type}")
        if a.nullable != e.nullable:
            problems.append(f"{a.name}: nullable {a.nullable} != {e.nullable}")
    return problems


def read_table(run_dir: Path, manifest: dict[str, Any], name: str) -> pa.Table:
    """Read one table, verify it against its run's contract, return it in the CURRENT contract."""
    version = manifest["schema_version"]
    if version not in SUPPORTED_SCHEMA_VERSIONS:
        raise DataValidationError(f"unsupported schema_version {version}")
    table = pq.read_table(run_dir / manifest["files"][name]["path"])
    problems = schema_problems(table.schema, contract_for(version)[name])
    if problems:
        raise DataValidationError(f"{name}: schema mismatch: {'; '.join(problems)}")
    return upgrade_table(name, table, version)


def to_typed_frame(table: pa.Table, contract: TableSchema | None = None) -> pd.DataFrame:
    """Arrow -> pandas without lossy conversions (see the module docstring)."""
    nullable = {c.name: c.nullable for c in contract.columns} if contract else {}
    columns: dict[str, pd.Series] = {}
    for field_ in table.schema:
        col = table.column(field_.name)
        t = field_.type
        if pa.types.is_integer(t) and (nullable.get(field_.name, True) or col.null_count):
            # Arrow -> pandas nullable Int64 directly (vectorized; never via float64)
            series = col.to_pandas(types_mapper=lambda _t: pd.Int64Dtype())
        elif pa.types.is_decimal(t):
            series = pd.Series(pd.arrays.ArrowExtensionArray(col))
        elif pa.types.is_date32(t):
            series = col.to_pandas(date_as_object=False)
        else:
            series = col.to_pandas()
        columns[field_.name] = series.reset_index(drop=True)
    return pd.DataFrame(columns)
