"""`mgip transform`: rebuild the mart (dimensions, facts, aggregates, KPI views) atomically.

One transaction:
  1. SET LOCAL TimeZone = 'UTC' (all date bucketing is UTC by KPI definition).
  2. Create mart.kpi_params / mart.seller_risk_thresholds and fill them from the KPI catalog,
     the seller risk rules and the loaded run's manifest (snapshot = KPI "data end").
  3. Execute sql/marts/NN_*.sql, then sql/kpis/NN_*.sql, in name order.
  3b. Execute sql/bi (Power BI views) and sql/agent (AI-analyst views), then apply the agent
      allowlist grants (config/agent_allowlist.yaml; deny by default).
  4. ANALYZE the rebuilt tables, then run every sql/quality/mart assertion.
  5. COMMIT only if every file and assertion succeeded. Otherwise ROLLBACK, which leaves the
     previous mart untouched (PostgreSQL DDL is transactional).
"""

from __future__ import annotations

import json
import logging
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml
from sqlalchemy import Connection, Engine, text

from mgip.agent.sql.grants import apply_agent_grants
from mgip.analytics.customer.config import CustomerAnalyticsConfig, load_customer_config
from mgip.analytics.kpi_catalog import KpiCatalog, load_kpi_catalog
from mgip.config.settings import PROJECT_ROOT, get_settings
from mgip.db.ddl import apply_ddl
from mgip.db.sqlrun import assertion_violations, execute_file, sql_files
from mgip.exceptions import ConfigError, PipelineError
from mgip.ml.seller_risk.config import SellerRiskMlConfig, load_ml_config
from mgip.pipeline.monitoring import PipelineRun, last_successful_load, sanitize_error

log = logging.getLogger(__name__)

MARTS_DIR = PROJECT_ROOT / "sql" / "marts"
KPIS_DIR = PROJECT_ROOT / "sql" / "kpis"
BI_DIR = PROJECT_ROOT / "sql" / "bi"  # presentation views for Power BI (Phase 6)
AGENT_DIR = PROJECT_ROOT / "sql" / "agent"  # safe context views for the AI analyst (Phase 7B)
MART_ASSERTIONS_DIR = PROJECT_ROOT / "sql" / "quality" / "mart"
RISK_RULES_PATH = PROJECT_ROOT / "config" / "seller_risk_rules.yaml"
PARAMS_FILE = "00_kpi_params.sql"
CUSTOMER_PARAMS_FILE = "49_customer_params.sql"
ML_PARAMS_FILE = "44_ml_params.sql"


@dataclass
class TransformResult:
    run_id: str
    pipeline_run_id: int | None
    file_seconds: dict[str, float] = field(default_factory=dict)
    row_counts: dict[str, int] = field(default_factory=dict)
    assertions: dict[str, int] = field(default_factory=dict)
    timings: dict[str, float] = field(default_factory=dict)


def load_risk_rules(path: Path = RISK_RULES_PATH) -> dict[str, Any]:
    try:
        rules: dict[str, Any] = yaml.safe_load(path.read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError) as exc:
        raise ConfigError(f"Cannot read seller risk rules {path}: {exc}") from exc
    for key in ("window_days", "min_lines", "metrics"):
        if key not in rules:
            raise ConfigError(f"seller_risk_rules.yaml is missing '{key}'")
    return rules


def resolve_loaded_run(engine: Engine, raw_root: Path) -> dict[str, Any]:
    """The manifest of the run currently in core (latest successful load)."""
    loaded = last_successful_load(engine)
    if loaded is None:
        raise PipelineError(
            "No successful load recorded in ops.pipeline_runs. Run `mgip load` first."
        )
    path = raw_root / loaded["run_id"] / "manifest.json"
    if not path.is_file():
        raise PipelineError(f"Manifest of the loaded run not found: {path}")
    manifest: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
    if manifest["dataset_fingerprint"] != loaded["dataset_fingerprint"]:
        raise PipelineError("Loaded run fingerprint does not match its manifest on disk.")
    return manifest


def build_params(
    catalog: KpiCatalog, risk: dict[str, Any], manifest: dict[str, Any]
) -> dict[str, Any]:
    shared = catalog.shared_definitions
    attr = catalog.conversion_attribution
    if risk["min_lines"] != shared.min_seller_lines_for_rate:
        raise ConfigError("seller_risk_rules.min_lines differs from KPI min_seller_lines_for_rate")
    return {
        "run_id": manifest["run_id"],
        "fp": manifest["dataset_fingerprint"],
        "catalog_version": catalog.version,
        "window_start": manifest["time_window"]["start"],
        "snapshot_ts": manifest["time_window"]["snapshot_ts"],
        "attribution_window": f"{attr.attribution_window_minutes} minutes",
        "exclude_bots": attr.exclude_bot_sessions,
        "require_match": attr.require_customer_match,
        "sla": f"{shared.seller_handling_sla_days} days",
        "return_window": f"{shared.return_window_days} days",
        "neg_rating": shared.negative_review_max_rating,
        "min_lines": shared.min_seller_lines_for_rate,
        "completed": list(shared.completed_return_statuses),
        "fault_cancel": list(shared.seller_fault_cancellation_reasons),
        "fault_return": list(shared.seller_fault_return_reasons),
        "risk_window": f"{int(risk['window_days'])} days",
        "risk_min_lines": int(risk["min_lines"]),
    }


def _insert_params(conn: Connection, params: dict[str, Any], risk: dict[str, Any]) -> None:
    conn.execute(
        text(
            "INSERT INTO mart.kpi_params (run_id, dataset_fingerprint, kpi_catalog_version, "
            "window_start_date, snapshot_ts, snapshot_date, attribution_window, "
            "exclude_bot_sessions, require_customer_match, seller_handling_sla, return_window, "
            "negative_review_max_rating, min_seller_lines_for_rate, completed_return_statuses, "
            "seller_fault_cancellation_reasons, seller_fault_return_reasons, risk_window, "
            "risk_min_lines) VALUES (:run_id, :fp, :catalog_version, "
            "CAST(:window_start AS date), CAST(:snapshot_ts AS timestamptz), "
            "(CAST(:snapshot_ts AS timestamptz) AT TIME ZONE 'UTC')::date, "
            "CAST(:attribution_window AS interval), :exclude_bots, :require_match, "
            "CAST(:sla AS interval), CAST(:return_window AS interval), "
            ":neg_rating, :min_lines, :completed, :fault_cancel, :fault_return, "
            "CAST(:risk_window AS interval), :risk_min_lines)"
        ),
        params,
    )
    conn.execute(
        text(
            "INSERT INTO mart.seller_risk_thresholds (metric, medium, high, direction) "
            "VALUES (:metric, :medium, :high, :direction)"
        ),
        [
            {"metric": m, "medium": v["medium"], "high": v["high"], "direction": v["direction"]}
            for m, v in risk["metrics"].items()
        ],
    )


def _insert_ml_params(conn: Connection, cfg: SellerRiskMlConfig) -> None:
    conn.execute(
        text(
            "INSERT INTO mart.ml_params (config_version, feature_schema_version, "
            "horizon_snapshots, population_states, negatives_require_all_classified, "
            "feature_window_days, trend_recent_days) VALUES (:v, :fs, :h, :pop, :strict, :w, :tr)"
        ),
        {
            "v": cfg.version,
            "fs": cfg.feature_schema_version,
            "h": cfg.target.horizon_snapshots,
            "pop": list(cfg.target.population_states),
            "strict": cfg.target.negatives_require_all_classified,
            "w": cfg.features.window_days,
            "tr": cfg.features.trend_recent_days,
        },
    )


def _insert_customer_params(conn: Connection, cfg: CustomerAnalyticsConfig) -> None:
    """Phase 5A: customer analytics parameters and ordered segment rules from config."""
    conn.execute(
        text(
            "INSERT INTO mart.customer_params (inactivity_horizon_days, new_customer_window_days, "
            "recency_band_max_days, frequency_score_min_occasions, monetary_quantiles, "
            "asof_first_date) SELECT :h, :new, :rb, :fb, :q, "
            "(date_trunc('month', window_start_date) + interval '1 month')::date "
            "FROM mart.kpi_params"
        ),
        {
            "h": cfg.inactivity_horizon_days,
            "new": cfg.new_customer_window_days,
            "rb": list(cfg.rfm.recency_band_max_days),
            "fb": list(cfg.rfm.frequency_score_min_occasions),
            "q": cfg.rfm.monetary_quantiles,
        },
    )
    fields = (
        "recency_days_min",
        "recency_days_max",
        "tenure_days_min",
        "tenure_days_max",
        "r_min",
        "r_max",
        "f_min",
        "f_max",
        "m_min",
        "m_max",
    )
    conn.execute(
        text(
            "INSERT INTO mart.customer_segment_rules (priority, segment, "
            + ", ".join(fields)
            + ") "
            "VALUES (:priority, :segment, " + ", ".join(f":{f}" for f in fields) + ")"
        ),
        [
            {"priority": i, "segment": r.segment, **{f: getattr(r, f) for f in fields}}
            for i, r in enumerate(cfg.segments, start=1)
        ],
    )


def mart_relations(conn: Connection) -> list[tuple[str, str]]:
    rows = conn.execute(
        text(
            "SELECT c.relname, c.relkind FROM pg_class c "
            "JOIN pg_namespace n ON n.oid = c.relnamespace "
            "WHERE n.nspname = 'mart' AND c.relkind IN ('r', 'v') ORDER BY c.relname"
        )
    ).all()
    return [(r[0], r[1]) for r in rows]


def run_transform(  # noqa: PLR0915 (linear, documented step sequence)
    engine: Engine,
    raw_root: Path,
    *,
    extra_sql_files: list[Path] | None = None,
    catalog: KpiCatalog | None = None,
) -> TransformResult:
    """Rebuild mart atomically. ``extra_sql_files`` (tests) run after the KPI views."""
    t0 = time.perf_counter()
    apply_ddl(engine)
    manifest = resolve_loaded_run(engine, raw_root)
    monitor = PipelineRun(engine, manifest["run_id"], "transform", manifest)
    result = TransformResult(manifest["run_id"], monitor.start())
    try:
        params = build_params(catalog or load_kpi_catalog(), risk := load_risk_rules(), manifest)
        customer_cfg = load_customer_config()
        ml_cfg = load_ml_config()
        mart_files = sql_files(MARTS_DIR)
        if not mart_files or mart_files[0].name != PARAMS_FILE:
            raise PipelineError(f"{PARAMS_FILE} must be the first file in {MARTS_DIR}")
        files = (
            mart_files
            + sql_files(KPIS_DIR)
            + sql_files(BI_DIR)
            + sql_files(AGENT_DIR)
            + list(extra_sql_files or [])
        )
        assertions = sql_files(MART_ASSERTIONS_DIR)
        # parameter tables are filled right after the file that creates them
        hooks: dict[str, Callable[[Connection], None]] = {
            PARAMS_FILE: lambda c: _insert_params(c, params, risk),
            CUSTOMER_PARAMS_FILE: lambda c: _insert_customer_params(c, customer_cfg),
            ML_PARAMS_FILE: lambda c: _insert_ml_params(c, ml_cfg),
        }
        with engine.begin() as conn:
            conn.exec_driver_sql("SET LOCAL TimeZone = 'UTC'")
            conn.exec_driver_sql("SET LOCAL lock_timeout = '60s'")
            for path in files:
                t = time.perf_counter()
                try:
                    execute_file(conn, path)
                except Exception as exc:
                    raise PipelineError(f"{path.name} failed: {exc}") from exc
                hook = hooks.get(path.name)
                if hook is not None:
                    hook(conn)
                result.file_seconds[path.name] = round(time.perf_counter() - t, 3)
                log.info("transform %-32s %.2fs", path.name, result.file_seconds[path.name])

            # Phase 7B: deny-by-default agent privileges, re-granted from the allowlist in this
            # same transaction (rebuilt objects never leave the agent with stale or broad grants)
            t = time.perf_counter()
            apply_agent_grants(conn, get_settings().mgip_agent_user)
            result.timings["agent_grants"] = round(time.perf_counter() - t, 3)

            t = time.perf_counter()
            relations = mart_relations(conn)
            for name, kind in relations:
                if kind == "r":
                    conn.exec_driver_sql(f"ANALYZE mart.{name}")
            result.timings["analyze"] = round(time.perf_counter() - t, 3)

            t = time.perf_counter()
            for path in assertions:
                result.assertions[path.stem] = assertion_violations(conn, path, "rows")
            result.timings["assertions"] = round(time.perf_counter() - t, 3)
            failed = {k: v for k, v in result.assertions.items() if v}
            if failed:
                raise PipelineError(f"Mart assertions failed (offending rows): {failed}")
            for name, kind in relations:
                if kind == "r":
                    result.row_counts[name] = int(
                        conn.exec_driver_sql(f"SELECT count(*) FROM mart.{name}").scalar_one()  # noqa: S608
                    )
        result.timings["transaction"] = round(
            sum(result.file_seconds.values())
            + result.timings["agent_grants"]
            + result.timings["analyze"]
            + result.timings["assertions"],
            3,
        )
        result.timings["total"] = round(time.perf_counter() - t0, 3)
    except Exception as exc:
        monitor.fail(f"{type(exc).__name__}: {exc}", details={"file_seconds": result.file_seconds})
        log.error("transform failed and was rolled back: %s", sanitize_error(str(exc))[:500])
        raise
    monitor.record_checks(
        [
            {"family": "mart", "name": k, "severity": "error", "passed": v == 0, "violations": v}
            for k, v in result.assertions.items()
        ]
    )
    monitor.succeed(
        rows_loaded=sum(result.row_counts.values()),
        row_counts=result.row_counts,
        details={"file_seconds": result.file_seconds, "timings": result.timings},
    )
    return result
