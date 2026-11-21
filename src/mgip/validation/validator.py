"""Validation gate for a generated run (Phase 3). Nothing is ever repaired.

Check families, in order:
  integrity    manifest, SHA-256 of every file, row counts, exact Parquet schemas (stops on failure)
  config       the run's config snapshot matches its hash; KPI rules used at generation time equal
               the current catalog (shared definitions + attribution)
  schema       pandera: nullability, primary-key uniqueness, value domains, ranges
  primary_key, nullability, foreign_key, timestamp, business, attribution, reviews, seller_quality
               the Phase 2 data-quality checks, re-run on the *typed files* (not generator memory)
  db_parity    rules the PostgreSQL DDL enforces that the families above don't cover, so a
               validated run cannot fail on a CHECK constraint during COPY

Severity: "error" blocks loading. "warning" covers distributional expectations
(e.g. conversion rate near target) that describe the data but don't threaten integrity.
"""

from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

import numpy as np
import pandas as pd
import pyarrow as pa

from mgip.analytics.kpi_catalog import KpiCatalog, load_kpi_catalog
from mgip.generation.config import GeneratorConfig
from mgip.generation.generator import GeneratedDataset
from mgip.generation.quality import CHECK_FAMILIES, _cents, run_quality_checks
from mgip.generation.schema import TABLE_ORDER, TABLES
from mgip.generation.writer import CONFIG_SNAPSHOT
from mgip.validation.reader import read_table, to_typed_frame, verify_run_files
from mgip.validation.schemas import build_schemas, run_pandera

Severity = Literal["error", "warning"]
REPORT_NAME = "validation_report.json"
INT16_MAX = 32767

# Distributional expectations: reported, but they don't block loading
WARNING_CHECKS = frozenset(
    {
        "unattributed order share within +/-1pp of config",
        "anonymous sessions can convert (at least one does)",
        "multi-order sessions exist and count once",
        "session conversion rate within 5% (relative) of target",
        "unverified reviews exist",
    }
)
WARNING_FAMILIES = frozenset({"seller_quality"})


@dataclass
class ValidationCheck:
    family: str
    name: str
    severity: Severity
    passed: bool
    violations: int
    detail: str = ""


@dataclass
class ValidationResult:
    run_id: str
    run_dir: Path
    manifest: dict[str, Any]
    checks: list[ValidationCheck] = field(default_factory=list)
    metrics: dict[str, Any] = field(default_factory=dict)
    timings: dict[str, float] = field(default_factory=dict)
    tables: dict[str, pa.Table] = field(default_factory=dict)

    @property
    def errors(self) -> list[ValidationCheck]:
        return [c for c in self.checks if not c.passed and c.severity == "error"]

    @property
    def warnings(self) -> list[ValidationCheck]:
        return [c for c in self.checks if not c.passed and c.severity == "warning"]

    @property
    def passed(self) -> bool:
        return bool(self.checks) and not self.errors

    def add(
        self,
        family: str,
        name: str,
        violations: int | float | np.number,
        detail: str = "",
        severity: Severity | None = None,
    ) -> None:
        sev: Severity = severity or (
            "warning" if family in WARNING_FAMILIES or name in WARNING_CHECKS else "error"
        )
        self.checks.append(
            ValidationCheck(family, name, sev, violations == 0, int(violations), detail)
        )

    def to_dict(self) -> dict[str, Any]:
        summary: dict[str, dict[str, int]] = {}
        for c in self.checks:
            s = summary.setdefault(c.family, {"passed": 0, "failed_error": 0, "failed_warning": 0})
            key = "passed" if c.passed else f"failed_{c.severity}"
            s[key] += 1
        return {
            "run_id": self.run_id,
            "dataset_fingerprint": self.manifest.get("dataset_fingerprint"),
            "profile": self.manifest.get("profile"),
            "seed": self.manifest.get("seed"),
            "validated_at": datetime.now(UTC).isoformat(timespec="seconds"),
            "passed": self.passed,
            "n_checks": len(self.checks),
            "n_errors": len(self.errors),
            "n_warnings": len(self.warnings),
            "summary_by_family": summary,
            "timings_seconds": self.timings,
            "checks": [asdict(c) for c in self.checks],
            "metrics": self.metrics,
        }


def validate_run(run_dir: Path, catalog: KpiCatalog | None = None) -> ValidationResult:
    t0 = time.perf_counter()
    files = verify_run_files(run_dir)
    result = ValidationResult(files.manifest["run_id"], run_dir, files.manifest)
    for name in files.passed_checks:
        result.add("integrity", name, 0)
    for issue in files.issues:
        result.add("integrity", issue.name, 1, issue.detail)
    result.timings["integrity"] = round(time.perf_counter() - t0, 3)
    if not files.ok:
        return result  # never parse data whose bytes or schema are unverified

    t = time.perf_counter()
    m = files.manifest
    result.tables = {name: read_table(run_dir, m, name) for name in TABLE_ORDER}
    frames = {name: to_typed_frame(result.tables[name], TABLES[name]) for name in TABLE_ORDER}
    truth = {
        name: pd.read_parquet(run_dir / entry["path"])
        for name, entry in m.get("truth_files", {}).items()
    }
    result.timings["read"] = round(time.perf_counter() - t, 3)

    t = time.perf_counter()
    snapshot = json.loads(
        (run_dir / m.get("config_snapshot", CONFIG_SNAPSHOT)).read_text(encoding="utf-8")
    )
    config = GeneratorConfig.model_validate(snapshot["generation_config"])
    current = catalog or load_kpi_catalog()
    result.add(
        "config",
        "config snapshot matches manifest config_hash",
        int(config.fingerprint() != m["config_hash"]),
    )
    result.add(
        "config",
        "KPI shared definitions unchanged since generation",
        int(
            current.shared_definitions.model_dump(mode="json") != snapshot["kpi_shared_definitions"]
        ),
    )
    result.add(
        "config",
        "attribution rules unchanged since generation",
        int(
            current.conversion_attribution.model_dump(mode="json")
            != snapshot["conversion_attribution"]
        ),
    )
    result.timings["config"] = round(time.perf_counter() - t, 3)

    t = time.perf_counter()
    for r in run_pandera(frames, build_schemas(config, current)):
        result.add("schema", r["name"], r["violations"], r.get("detail", ""))
    result.timings["schema"] = round(time.perf_counter() - t, 3)

    t = time.perf_counter()
    dataset = GeneratedDataset(
        tables=frames,
        truth=truth,
        profile_name=m["profile"],
        profile=config.profile(m["profile"]).model_validate(m["profile_volumes"]),
        seed=m["seed"],
        config=config,
        catalog=current,
        snapshot_ts=pd.Timestamp(m["time_window"]["snapshot_ts"]),
    )
    families = set(CHECK_FAMILIES)
    if (
        "order_attribution_scenario" not in truth
    ):  # truth is optional; it only adds the intent comparison
        families.discard("attribution")
    # Each family runs on its own and fails closed: corrupted data (e.g. duplicate keys) can make
    # a dependent check impossible to evaluate, and that is itself an error, never a pass.
    for family in CHECK_FAMILIES:
        if family not in families:
            continue
        try:
            report = run_quality_checks(dataset, only={family})
        except Exception as exc:  # any failure to evaluate is reported as an error
            result.add(
                family,
                f"{family} checks could be evaluated",
                1,
                f"{type(exc).__name__}: {exc}"[:500],
                severity="error",
            )
            continue
        for c in report.checks:
            result.add(c.category, c.name, c.violations, c.detail)
        result.metrics.update(report.metrics)
    result.timings["data_quality"] = round(time.perf_counter() - t, 3)

    t = time.perf_counter()
    _db_parity(result, frames)
    result.timings["db_parity"] = round(time.perf_counter() - t, 3)
    result.timings["total"] = round(time.perf_counter() - t0, 3)
    return result


def _db_parity(result: ValidationResult, t: dict[str, pd.DataFrame]) -> None:
    """Mirror DDL constraints not already covered, so COPY never fails on a validated run."""
    add = result.add
    s = t["sessions"]
    add(
        "db_parity",
        "sessions: is_bounce = (pages_viewed = 1)",
        (s["is_bounce"] != (s["pages_viewed"] == 1)).sum(),
    )
    items = t["order_items"]
    add(
        "db_parity",
        "order_items: unique (order_id, product_id)",
        items.duplicated(["order_id", "product_id"]).sum(),
    )
    p = t["products"]
    add(
        "db_parity",
        "products: unit_cost <= list_price",
        (_cents(p["unit_cost"]) > _cents(p["list_price"])).sum(),
    )
    o = t["orders"]
    add(
        "db_parity",
        "orders: discount_amount <= items_subtotal",
        (_cents(o["discount_amount"]) > _cents(o["items_subtotal"])).sum(),
    )
    add(
        "db_parity",
        "orders: currency is a 3-letter code",
        (~o["currency"].str.fullmatch(r"[A-Z]{3}")).sum(),
    )
    sh = t["shipments"]
    add(
        "db_parity",
        "shipments: label_created <=> shipped_ts IS NULL",
        (sh["shipment_status"].eq("label_created") != sh["shipped_ts"].isna()).sum(),
    )
    cats = t["categories"]
    add(
        "db_parity",
        "categories: not their own parent",
        (cats["parent_category_id"].astype("Int64") == cats["category_id"]).fillna(False).sum(),
    )
    add("db_parity", "categories: unique category_name", cats["category_name"].duplicated().sum())
    for table, col in (
        ("customers", "city"),
        ("sellers", "seller_name"),
        ("products", "product_name"),
        ("products", "brand"),
    ):
        add("db_parity", f"{table}.{col}: non-empty", (t[table][col].str.len() == 0).sum())
    for table, col in (("customers", "country"), ("sellers", "country")):
        add(
            "db_parity",
            f"{table}.{col}: 2-letter code",
            (~t[table][col].str.fullmatch(r"[A-Z]{2}")).sum(),
        )
    pay = t["payments"]
    add(
        "db_parity",
        "payments: paid_ts >= attempted_ts",
        (pay["paid_ts"] < pay["attempted_ts"]).sum(),
    )
    add(
        "db_parity",
        "smallint columns fit in int16",
        int(
            sum(
                (np.abs(t[tb][c].astype("int64")) > INT16_MAX).sum()
                for tb, c in (
                    ("sessions", "pages_viewed"),
                    ("order_items", "quantity"),
                    ("payments", "installments"),
                    ("reviews", "rating"),
                )
            )
        ),
    )


def write_report(result: ValidationResult, processed_root: Path) -> Path:
    out_dir = processed_root / result.run_id
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / REPORT_NAME
    path.write_text(json.dumps(result.to_dict(), indent=2, default=str), encoding="utf-8")
    return path


def read_report(processed_root: Path, run_id: str) -> dict[str, Any] | None:
    path = processed_root / run_id / REPORT_NAME
    if not path.is_file():
        return None
    report: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
    return report
