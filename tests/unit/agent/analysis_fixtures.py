"""Hand-built template results for Phase 7D unit tests.

Metadata is produced exactly as ``mgip.agent.semantic.service`` produces it (KPI name, unit, format,
definition, caveats from the real semantic layer), so the fixtures exercise the same contract as live
results. Values are hand-computed in each test.
"""

from __future__ import annotations

from datetime import date
from decimal import Decimal
from functools import lru_cache
from typing import Any

from mgip.agent.analysis.evidence import EvidenceBundle
from mgip.agent.semantic.catalog import SemanticLayer, load_semantic_layer
from mgip.agent.semantic.service import TemplateResult


@lru_cache(maxsize=1)
def layer() -> SemanticLayer:
    return load_semantic_layer()


def bundle() -> EvidenceBundle:
    return EvidenceBundle(layer().catalog.synthetic_data_disclaimer)


def D(x: str | int) -> Decimal:  # noqa: N802 (short helper for readable fixtures)
    return Decimal(str(x))


def result(
    template_id: str,
    rows: list[dict[str, Any]],
    params: dict[str, Any] | None = None,
    *,
    truncated: bool = False,
    columns: tuple[str, ...] | None = None,
) -> TemplateResult:
    lay = layer()
    t = lay.templates[template_id]
    d = lay.definition(t.kpi)
    ctx = lay.context(t.kpi)
    basis = lay.catalog.time_bases[ctx.time_basis]
    values: dict[str, Any] = {p: None for p in t.params}
    for k, v in (params or {}).items():
        values[k] = v.isoformat() if isinstance(v, date) else v
    cols = columns or (tuple(rows[0]) if rows else ("numerator", "denominator", "value"))
    md = {
        "template_id": t.id,
        "template_title": t.title,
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
        "breakdown": t.breakdown,
        "time_basis": {"id": ctx.time_basis, "period_date": basis.period_date,
                       "description": basis.description},
        "parameters": values,
        "sources": [f"mart.{s}" for s in t.sources],
        "key_columns": list(t.key_columns),
        "executed_sql": "SELECT 1",
        "row_count": len(rows),
        "truncated": truncated,
        "duration_ms": 0,
        "dataset": {"dataset_run_id": "fixture", "kpi_catalog_version": 2,
                    "window_start_date": "2023-01-01", "snapshot_date": "2026-01-01",
                    "is_synthetic": True, "data_note": "synthetic"},
        "synthetic_data_disclaimer": lay.catalog.synthetic_data_disclaimer,
        "caveats": lay.caveats_for(t.kpi),
        "notes": [],
    }  # fmt: skip
    return TemplateResult(t.id, t.kpi, cols, [tuple(r.get(c) for c in cols) for r in rows], md)


def total(template_id: str, num: Any, den: Any, value: Any, **params: Any) -> TemplateResult:
    return result(template_id, [{"numerator": num, "denominator": den, "value": value}], params)


def month(y: int, m: int) -> date:
    return date(y, m, 1)
