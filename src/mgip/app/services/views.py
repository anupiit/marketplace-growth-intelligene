"""Display models for the UI (Phase 7F): pure functions, no Streamlit and no database.

Every number is produced by Phase 7D (``ops``, ``format_value``) from a Phase 7C template result.
This module only arranges results for display. Plot columns are floats, used for drawing only; the
text a user reads is always the 7D formatted value.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, timedelta
from typing import Any

import pandas as pd

from mgip.agent.analysis import ops
from mgip.agent.analysis.evidence import EvidenceBundle, format_value
from mgip.agent.graph.workflow import DatasetWindow
from mgip.agent.semantic.service import TemplateResult
from mgip.agent.verify import render_value

TEMPORAL = ("month_start", "cohort_month", "snapshot_date", "months_since_first_order")


@dataclass(frozen=True)
class Period:
    label: str
    start: date
    end: date

    def params(self) -> dict[str, str]:
        return {"period_start": self.start.isoformat(), "period_end": self.end.isoformat()}

    def months(self) -> dict[str, str]:
        return {
            "month_from": self.start.replace(day=1).isoformat(),
            "month_to": self.end.replace(day=1).isoformat(),
        }


def full_years(window: DatasetWindow) -> list[Period]:
    """Calendar years fully inside the data window (data end is exclusive)."""
    first, end = date.fromisoformat(window.window_start), date.fromisoformat(window.data_end)
    out = []
    for y in range(first.year, end.year + 1):
        start, stop = date(y, 1, 1), date(y, 12, 31)
        if start >= first and stop < end:
            out.append(Period(str(y), start, stop))
    return out


def whole_window(window: DatasetWindow) -> Period:
    first, end = date.fromisoformat(window.window_start), date.fromisoformat(window.data_end)
    return Period("full history", first, end - timedelta(days=1))


@dataclass(frozen=True)
class KpiCard:
    kpi_id: str
    name: str
    value: str
    period: str
    change: str | None  # absolute change, formatted (pp for rates)
    change_pct: str | None
    assessment: str | None  # improvement | deterioration | neutral
    direction: str | None
    template_id: str
    evidence_ids: tuple[str, ...]
    caveat_ids: tuple[str, ...]


def kpi_card(current: TemplateResult, previous: TemplateResult | None, disclaimer: str) -> KpiCard:
    """One KPI value (and its change vs the previous period), entirely from 7D evidence."""
    b = EvidenceBundle(disclaimer)
    cur = ops.kpi_value(current, b)
    change = pct = assessment = direction = None
    ids = [cur.id]
    if previous is not None:
        prev = ops.kpi_value(previous, b)
        comp = ops.compare(cur, prev, b)
        change, direction = render_value(comp.absolute), comp.direction
        pct = render_value(comp.relative) if comp.relative.value is not None else None
        assessment = comp.absolute.assessment
        ids += [prev.id, comp.absolute.id, comp.relative.id]
    return KpiCard(
        kpi_id=cur.metric_id,
        name=cur.metric_name,
        value=cur.formatted(),
        period=cur.period.label if cur.period else "",
        change=change,
        change_pct=pct,
        assessment=assessment,
        direction=direction,
        template_id=current.template_id,
        evidence_ids=tuple(ids),
        caveat_ids=tuple(sorted(b.required_caveats())),
    )


def _label(rec: dict[str, Any], keys: list[str]) -> str:
    parts = []
    for k in keys:
        v = rec.get(k)
        if k == "seller_id" and rec.get("seller_name"):
            parts.append(f"{rec['seller_name']} ({v})")
        else:
            parts.append(str(v))
    return " / ".join(parts)


def frame(result: TemplateResult) -> pd.DataFrame:
    """Rows of a template result as a display frame.

    Columns: ``key`` (display label), ``x`` (date or label), ``value_text`` (7D formatted value),
    ``value`` (float, for plotting only), ``numerator`` and ``denominator`` (as text), plus
    ``status`` for NULL / suppressed / censored rows. The breakdown key and any flags are kept.
    """
    md = result.metadata
    unit, fmt = md["kpi"]["unit"], md["kpi"]["format"]
    keys = [k for k in md["key_columns"] if k not in TEMPORAL]
    temporal = next((k for k in md["key_columns"] if k in TEMPORAL), None)
    rows: list[dict[str, Any]] = []
    for rec in result.records():
        v = rec.get("value")
        status = "ok"
        if rec.get("is_suppressed") or (rec.get("months_suppressed") or 0) > 0:
            status = "suppressed"
        elif rec.get("is_fully_observed") is False:
            status = "censored (not yet observable)"
        elif v is None:
            status = "not measurable"
        rows.append(
            {
                "key": _label(rec, keys)
                if keys
                else (str(rec.get(temporal)) if temporal else md["kpi"]["name"]),
                "x": rec.get(temporal)
                if temporal
                else _label(rec, keys)
                if keys
                else md["kpi"]["name"],
                "value": None if v is None else float(v),
                "value_text": format_value(None if v is None else _dec(v), unit, fmt),
                "numerator": None if rec.get("numerator") is None else str(rec["numerator"]),
                "denominator": None if rec.get("denominator") is None else str(rec["denominator"]),
                "status": status,
                **{
                    k: rec[k]
                    for k in (
                        "risk_tier",
                        "is_refund_mature",
                        "median_delivery_days",
                        "p90_delivery_days",
                        "sellers_in_scope",
                    )
                    if k in rec
                },
            }
        )
    df = pd.DataFrame(rows)
    df.attrs["unit"] = unit  # lets charts format the axis like the values
    return df


def _dec(v: Any) -> Any:
    from mgip.agent.analysis.evidence import to_decimal  # noqa: PLC0415

    return to_decimal(v)


@dataclass(frozen=True)
class Share:
    label: str
    value_text: str
    share_text: str
    cumulative_text: str
    share: float | None


def shares(
    result: TemplateResult, disclaimer: str, total: TemplateResult | None = None
) -> list[Share]:
    """Contribution of each segment (7D ``contribution``; rates use their pooled numerator)."""
    b = EvidenceBundle(disclaimer)
    tot = ops.kpi_value(total, b) if total is not None else None
    # 7D decides additivity: sums and the shared-denominator cancellation reasons contribute their
    # values; other rates contribute their pooled numerator
    measure = None if ops.ResultView(result).is_additive else "numerator"
    out = []
    for c in ops.contribution(result, b, measure, tot):  # type: ignore[arg-type]
        out.append(
            Share(
                c.part.subject_label,
                render_value(c.part),
                c.share.formatted(),
                c.cumulative.formatted(),
                None if c.share.value is None else float(c.share.value),
            )
        )
    return out


def notes_and_caveats(result: TemplateResult) -> tuple[list[str], list[dict[str, str]]]:
    md = result.metadata
    return list(md["notes"]), list(md["caveats"])
