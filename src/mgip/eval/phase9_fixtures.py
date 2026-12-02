"""Hand-built template results for the Phase 9F evaluation (no database).

A *fixture runner* stands in for the production runner (7C ``run_template`` as ``mgip_agent``): the
insight engine, the diagnoser and the summary service plan their calls through the unchanged
resolver, and the runner answers each ``(template id, parameters)`` from rows written in the
evaluation dataset. A call the fixture does not define returns ZERO ROWS (missing data, never zero).

Rows are written in a compact form: ``n`` = numerator, ``d`` = denominator; ``value`` is n / d for a
rate (undefined when d is zero), n for an amount (no ``d`` key). Metadata is built exactly as the
semantic service builds it (KPI name, unit, format, caveats from the real semantic layer), the same
contract as ``tests/unit/agent/analysis_fixtures.py``.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import date
from decimal import Decimal
from typing import Any

from mgip.agent.intel.model import PeriodPair
from mgip.agent.semantic.catalog import SemanticLayer
from mgip.agent.semantic.service import TemplateResult

DATE_COLUMNS = frozenset({"month_start", "cohort_month", "snapshot_date"})
PERIOD_PARAMS = ("period_start", "month_from", "cohort_from", "snapshot_from", "snapshot_date")


def _dec(v: Any) -> Any:
    """Numbers (and numeric strings, for exact decimals such as "950.01") as Decimal."""
    if v is None or isinstance(v, bool | date):
        return v
    return Decimal(str(v))


def expand_row(raw: Mapping[str, Any]) -> dict[str, Any]:
    """``{n, d, ...}`` -> ``{numerator, denominator, value, ...}`` (exact decimals)."""
    row: dict[str, Any] = {}
    for k, v in raw.items():
        if k in ("n", "d"):
            continue
        if k in DATE_COLUMNS and isinstance(v, str):
            row[k] = date.fromisoformat(v)
        elif isinstance(v, int | float) and not isinstance(v, bool):
            row[k] = _dec(v)
        else:
            row[k] = v
    if "n" in raw:
        n = _dec(raw["n"])
        row["numerator"] = n
        if "d" in raw:
            d = _dec(raw["d"])
            row["denominator"] = d
            row.setdefault("value", None if n is None or not d else n / d)
        else:
            row["denominator"] = None
            row.setdefault("value", n)
    return row


def entry_rows(entry: Any) -> tuple[list[dict[str, Any]], bool]:
    """Raw rows of one fixture entry and its truncation flag.

    Forms: a list of rows; ``{rows: [...], truncated: true}``; or the seller shorthand
    ``{sellers: [[value, count], ...], scope: N}`` (sellers 100, 101, ... in descending order)."""
    if entry is None:
        return [], False
    if isinstance(entry, Mapping):
        if "sellers" in entry:
            values = [v for v, n in entry["sellers"] for _ in range(int(n))]
            scope = int(entry.get("scope", len(values)))
            return [{"seller_id": 100 + i, "seller_name": f"Seller {100 + i}", "n": v,
                     "order_lines": 50, "sellers_in_scope": scope}
                    for i, v in enumerate(values)], False  # fmt: skip
        return list(entry.get("rows", [])), bool(entry.get("truncated"))
    return list(entry), False


def fixture_result(
    layer: SemanticLayer,
    template_id: str,
    rows: list[dict[str, Any]],
    params: Mapping[str, Any] | None = None,
    *,
    truncated: bool = False,
) -> TemplateResult:
    t = layer.templates[template_id]
    d = layer.definition(t.kpi)
    ctx = layer.context(t.kpi)
    basis = layer.catalog.time_bases[ctx.time_basis]
    values: dict[str, Any] = {p: None for p in t.params}
    for k, v in (params or {}).items():
        values[k] = v.isoformat() if isinstance(v, date) else v
    cols: tuple[str, ...] = ("numerator", "denominator", "value")
    if rows:
        seen: dict[str, None] = {}
        for r in rows:
            seen.update(dict.fromkeys(r))
        cols = tuple(seen)
    md = {
        "template_id": t.id,
        "template_title": t.title,
        "kpi": {"id": d.id, "name": d.name, "unit": d.unit, "direction": d.direction,
                "format": ctx.format.model_dump(exclude_none=True)},
        "definition": {"business_meaning": d.business_meaning, "formula": d.formula,
                       "numerator": d.numerator, "denominator": d.denominator,
                       "null_handling": d.null_handling, "grain": d.grain},
        "breakdown": t.breakdown,
        "time_basis": {"id": ctx.time_basis, "period_date": basis.period_date,
                       "description": basis.description},
        "parameters": values,
        "sources": [f"mart.{s}" for s in t.sources],
        "key_columns": list(t.key_columns),
        "executed_sql": "-- phase 9F fixture (no database)",
        "row_count": len(rows),
        "truncated": truncated,
        "duration_ms": 0,
        "dataset": {"dataset_run_id": "phase9f-fixture", "kpi_catalog_version": 2,
                    "window_start_date": "2023-01-01", "snapshot_date": "2026-01-01",
                    "is_synthetic": True, "data_note": "synthetic fixture"},
        "synthetic_data_disclaimer": layer.catalog.synthetic_data_disclaimer,
        "caveats": layer.caveats_for(t.kpi),
        "notes": [],
    }  # fmt: skip
    return TemplateResult(t.id, t.kpi, cols, [tuple(r.get(c) for c in cols) for r in rows], md)


def period_tag(params: Mapping[str, Any], pair: PeriodPair) -> str:
    """Which period a call covers: ``cur``, ``prev`` or ``hist`` (anything else, e.g. history)."""
    first = next((params[k] for k in PERIOD_PARAMS if params.get(k) is not None), None)
    if first is None:
        return "all"
    day = str(first)[:10]
    if day in (pair.current_start.isoformat(), pair.current_start.replace(day=1).isoformat()):
        return "cur"
    if day in (pair.previous_start.isoformat(), pair.previous_start.replace(day=1).isoformat()):
        return "prev"
    return "hist"


@dataclass
class FixtureRunner:
    """``runner(template_id, params)`` answered from ``data[template][tag]`` rows."""

    layer: SemanticLayer
    pair: PeriodPair
    data: Mapping[str, Mapping[str, Any]]
    calls: list[tuple[str, str]] = field(default_factory=list)  # (template, tag), in call order

    def __call__(self, template_id: str, params: dict[str, Any]) -> TemplateResult:
        tag = period_tag(params, self.pair)
        self.calls.append((template_id, tag))
        spec = self.data.get(template_id, {})
        raw, truncated = entry_rows(spec.get(tag, spec.get("any")))
        rows = [expand_row(r) for r in raw]
        return fixture_result(self.layer, template_id, rows, params, truncated=truncated)
