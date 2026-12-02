"""Run an approved KPI template and return rows plus structured metadata (Phase 7C).

Pipeline: select template (semantic layer) -> bind_params (closed registry) -> dataset-window
check -> render (typed literals in the AST) -> validate_sql (Phase 7B validator) ->
execute_validated (Phase 7B executor: mgip_agent only, read-only, timeout, row and byte limits)
-> metadata.

No LLM is involved. Python does not compute KPI values: it only reports what the approved SQL
returned and attaches the definition, caveats and notes from the catalog.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import date, timedelta
from decimal import Decimal
from typing import Any

from sqlalchemy import Engine

from mgip.agent.errors import AgentError, ErrorCode
from mgip.agent.semantic.catalog import SemanticLayer, get_semantic_layer
from mgip.agent.semantic.templates import QueryTemplate, bind_params, render
from mgip.agent.sql.executor import execute_validated
from mgip.agent.sql.guard import validate_sql
from mgip.agent.sql.policy import ValidatorPolicy, policy_from_database
from mgip.config.settings import get_settings
from mgip.db.engine import get_engine

DATASET_SQL = (
    "SELECT dataset_run_id, kpi_catalog_version, window_start_date, snapshot_date, "
    "is_synthetic, data_note FROM agent_dataset_info"
)
# (start param, end param, kind) checked against the dataset window
_WINDOWED = (
    ("period_start", "period_end", "day"),
    ("month_from", "month_to", "month"),
    ("cohort_from", "cohort_to", "month"),
    ("snapshot_from", "snapshot_to", "snapshot"),
)


@dataclass(frozen=True)
class TemplateResult:
    template_id: str
    kpi_id: str
    columns: tuple[str, ...]
    rows: list[tuple[Any, ...]]
    metadata: dict[str, Any] = field(default_factory=dict)

    def records(self) -> list[dict[str, Any]]:
        return [dict(zip(self.columns, r, strict=True)) for r in self.rows]


def _plain(value: object) -> object:
    if isinstance(value, date):
        return value.isoformat()
    if isinstance(value, Decimal):
        return str(value)
    return value


def _dataset_info(engine: Engine, policy: ValidatorPolicy) -> dict[str, Any]:
    q = validate_sql(DATASET_SQL, policy, max_rows=1)
    res = execute_validated(q, engine=engine, max_rows=1)
    if res.row_count != 1:
        raise AgentError(ErrorCode.E_DB_OTHER, "dataset context is unavailable")
    return dict(zip(res.columns, res.rows[0], strict=True))


def _check_window(
    template: QueryTemplate, values: Mapping[str, object], info: Mapping[str, Any], basis: str
) -> list[str]:
    """Reject ranges entirely outside the data; note partial overlap. Returns notes."""
    first: date = info["window_start_date"]
    snapshot: date = info["snapshot_date"]
    last_day = snapshot - timedelta(days=1)
    last_month = last_day.replace(day=1)
    notes: list[str] = []
    for lo_name, hi_name, kind in _WINDOWED:
        if lo_name not in template.params:
            continue
        lo, hi = values.get(lo_name), values.get(hi_name)
        upper = {"day": last_day, "month": last_month, "snapshot": snapshot}[kind]
        open_ended = basis == "promised_date"  # due shipments can carry later promise dates
        if isinstance(lo, date) and lo > upper and not open_ended:
            raise AgentError(
                ErrorCode.E_TEMPLATE_PARAM,
                f"{lo_name} {lo} is after the data end; data covers {first} to {upper}",
            )
        if isinstance(hi, date) and hi < first:
            raise AgentError(
                ErrorCode.E_TEMPLATE_PARAM,
                f"{hi_name} {hi} is before the data start; data covers {first} to {upper}",
            )
        if (isinstance(lo, date) and lo < first) or (
            isinstance(hi, date) and hi > upper and not open_ended
        ):
            notes.append(
                f"The requested range extends beyond the data ({first} to {upper}); "
                "only the covered part is included."
            )
    snap = values.get("snapshot_date")
    if isinstance(snap, date) and not first <= snap <= snapshot:
        raise AgentError(
            ErrorCode.E_TEMPLATE_PARAM,
            f"snapshot_date must be a monthly snapshot between {first} and {snapshot}",
        )
    return notes


def _result_notes(
    layer: SemanticLayer, kpi_id: str, cols: tuple[str, ...], rows: list[tuple[Any, ...]]
) -> list[str]:
    notes: list[str] = []
    recs = [dict(zip(cols, r, strict=True)) for r in rows]
    if not recs:
        notes.append(
            "No rows matched the filters (for example a category, seller or snapshot that does not "
            "exist in the data). This is not a value of zero."
        )
        return notes
    if any(r.get("value") is None for r in recs):
        notes.append(
            "Some values are blank (not measurable, not zero): "
            + layer.context(kpi_id).null_vs_zero
        )
    if any(r.get("is_suppressed") for r in recs) or any(
        (r.get("months_suppressed") or 0) > 0 for r in recs
    ):
        notes.append(
            "Some month-and-dimension groups are suppressed because a value had fewer than 10 "
            "sessions; they are excluded, so these figures may not add up to the monthly totals."
        )
    censored = sum(
        int(r.get("cohorts_censored") or 0) + int(r.get("cohorts_not_yet_observable") or 0)
        for r in recs
    )
    if censored or any(r.get("is_fully_observed") is False for r in recs):
        notes.append(
            "Censored cohort cells (not yet fully observed) are excluded; they are not zero."
        )
    if any(r.get("is_refund_mature") is False for r in recs):
        notes.append("Months flagged is_refund_mature = false can still change as refunds arrive.")
    if any("sellers_in_scope" in r for r in recs):
        notes.append(
            f"Ranked {len(recs)} of {recs[0]['sellers_in_scope']} sellers that meet the "
            "population minimum."
        )
    return notes


def run_template(
    template_id: str,
    params: Mapping[str, object] | None = None,
    *,
    engine: Engine | None = None,
    layer: SemanticLayer | None = None,
    policy: ValidatorPolicy | None = None,
    max_rows: int | None = None,
) -> TemplateResult:
    layer = layer or get_semantic_layer()
    template = layer.templates.get(template_id)
    if template is None:
        raise AgentError(ErrorCode.E_UNSUPPORTED, f"unknown template '{template_id}'")
    return _run(layer, template, params, engine=engine, policy=policy, max_rows=max_rows)


def run_kpi_query(
    kpi_id: str,
    breakdown: str = "total",
    params: Mapping[str, object] | None = None,
    *,
    engine: Engine | None = None,
    layer: SemanticLayer | None = None,
    policy: ValidatorPolicy | None = None,
    max_rows: int | None = None,
) -> TemplateResult:
    """Answer an approved KPI question: the template is chosen from (kpi, breakdown, filters)."""
    layer = layer or get_semantic_layer()
    template = layer.select_template(kpi_id, breakdown, (params or {}).keys())
    return _run(layer, template, params, engine=engine, policy=policy, max_rows=max_rows)


def _run(
    layer: SemanticLayer,
    template: QueryTemplate,
    params: Mapping[str, object] | None,
    *,
    engine: Engine | None,
    policy: ValidatorPolicy | None,
    max_rows: int | None,
) -> TemplateResult:
    values = bind_params(template, params)
    engine = engine or get_engine("agent")
    policy = policy or policy_from_database(engine)
    info = _dataset_info(engine, policy)
    ctx = layer.context(template.kpi)
    window_notes = _check_window(template, values, info, ctx.time_basis)

    max_rows = max_rows or get_settings().agent_max_rows
    validated = validate_sql(render(template, values), policy, max_rows=max_rows)
    res = execute_validated(validated, engine=engine, max_rows=max_rows)

    d = layer.definition(template.kpi)
    basis = layer.catalog.time_bases[ctx.time_basis]
    metadata: dict[str, Any] = {
        "template_id": template.id,
        "template_title": template.title,
        "kpi": {
            "id": d.id,
            "name": d.name,
            "unit": d.unit,
            "direction": d.direction,
            "format": ctx.format.model_dump(exclude_none=True),
        },
        "definition": {
            "business_meaning": d.business_meaning,
            "formula": d.formula,
            "numerator": d.numerator,
            "denominator": d.denominator,
            "null_handling": d.null_handling,
            "grain": d.grain,
        },
        "breakdown": template.breakdown,
        "time_basis": {
            "id": ctx.time_basis,
            "period_date": basis.period_date,
            "description": basis.description,
        },
        "parameters": {k: _plain(v) for k, v in values.items()},
        "sources": [f"mart.{s}" for s in template.sources],
        "key_columns": list(template.key_columns),
        "executed_sql": validated.sql,
        "row_count": res.row_count,
        "truncated": res.truncated,
        "duration_ms": res.duration_ms,
        "dataset": {k: _plain(v) for k, v in info.items()},
        "synthetic_data_disclaimer": layer.catalog.synthetic_data_disclaimer,
        "caveats": layer.caveats_for(template.kpi),
        "notes": window_notes + _result_notes(layer, template.kpi, res.columns, res.rows),
    }
    return TemplateResult(template.id, template.kpi, res.columns, res.rows, metadata)
