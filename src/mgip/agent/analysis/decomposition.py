"""Explain-change decomposition (Phase 7D): WHERE a KPI changed, never WHY.

Two exact, deterministic methods over two results of the same template (two periods):

* **Additive** (sums, counts, and the shared-denominator cancellation reasons): the change of the
  total is the sum of the segments' changes. With a partial list (the top N sellers), the segments
  present in both lists are shown and "all other sellers" = total change - shown changes, so the
  parts still add up exactly to the change of the approved total.
* **Rate / mix** (rates and means, e.g. on-time rate by carrier): the pooled rate is
  R = SUM(w_i * r_i) with weights w_i = den_i / SUM(den). Each segment's contribution splits into a
  *mix component* (w1 - w0) * (r0 + r1) / 2 and a *rate component* (r1 - r0) * (w0 + w1) / 2. This
  midpoint split is exact: mix + rate = w1 * r1 - w0 * r0 per segment, so the components add up to
  R1 - R0. A segment present in one period only has no rate change (its rate stands in for the
  missing one) and contributes through the mix component only.

Results are measured contributions. They are not causal explanations; every item carries the
``measured_not_causal`` caveat.
"""

from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal, localcontext
from typing import Any, Literal

from mgip.agent.analysis.evidence import (
    PRECISION,
    AnalysisError,
    Evidence,
    EvidenceBundle,
    Finding,
    Period,
    change_unit,
    divide,
    exact,
    make_evidence,
    to_decimal,
)
from mgip.agent.analysis.ops import ResultView, attach
from mgip.agent.semantic.service import TemplateResult

Subject = tuple[tuple[str, str], ...]
MAX_TOP = 100
RATE_TOLERANCE = Decimal("1e-12")


@dataclass(frozen=True)
class SegmentChange:
    subject: Subject
    change: Evidence  # the segment's measured contribution to the total change
    share_of_change: Evidence
    mix: Evidence | None = None
    rate: Evidence | None = None


@dataclass(frozen=True)
class Decomposition:
    method: Literal["additive", "rate_mix"]
    previous_value: Evidence
    current_value: Evidence
    total_change: Evidence
    segments: list[SegmentChange]
    residual: Evidence | None
    reconciliation_difference: Decimal  # SUM(parts) - total change (0 for an exact decomposition)


def _check_pair(cur: ResultView, prev: ResultView) -> None:
    if cur.template_id != prev.template_id:
        raise AnalysisError("both periods must use the same template")
    if not cur.subject_keys:
        raise AnalysisError(f"{cur.template_id} has no segments to decompose by")
    if cur.md["truncated"] or prev.md["truncated"]:
        raise AnalysisError("cannot decompose a truncated result")

    def other(p: dict[str, Any]) -> dict[str, Any]:
        return {
            k: v
            for k, v in p.items()
            if not k.startswith(("period_", "month_", "cohort_", "snapshot_"))
        }

    if other(cur.params) != other(prev.params):
        raise AnalysisError("both periods must use the same filters (only the period may differ)")
    if cur.whole_period() == prev.whole_period():
        raise AnalysisError("the two results cover the same period")


def _segments(view: ResultView) -> dict[Subject, dict[str, Any]]:
    out: dict[Subject, dict[str, Any]] = {}
    for r in view.records:
        out[view.subject(r)] = r
    return out


@exact
def explain_change(
    current: TemplateResult,
    previous: TemplateResult,
    bundle: EvidenceBundle,
    *,
    current_total: Evidence | None = None,
    previous_total: Evidence | None = None,
    top: int | None = None,
) -> Decomposition:
    """Decompose the change of a KPI between two periods by the template's breakdown dimension."""
    cur, prev = attach(bundle, current), attach(bundle, previous)
    _check_pair(cur, prev)
    if top is not None and not 1 <= top <= MAX_TOP:
        raise AnalysisError("top must be between 1 and 100")
    if cur.is_additive:
        return _additive(
            cur, prev, bundle, cur_total=current_total, prev_total=previous_total, top=top
        )
    return _rate_mix(cur, prev, bundle, cur_total=current_total, prev_total=previous_total, top=top)


def _common(cur: ResultView, prev: ResultView, caveats: tuple[str, ...]) -> dict[str, Any]:
    p0, p1 = prev.whole_period(), cur.whole_period()
    return {
        "metric_id": cur.kpi_id,
        "metric_name": cur.md["kpi"]["name"],
        "format": dict(cur.md["kpi"]["format"]),
        "template_ids": (cur.template_id,),
        "parameters": {"current": cur.params, "previous": prev.params},
        "period": Period.between(p0, p1) if p0 and p1 else None,
        "caveats": tuple(dict.fromkeys(cur.caveats() + prev.caveats() + caveats)),
    }


def _value_evidence(view: ResultView, value: Decimal | None, op: str, **kw: Any) -> Evidence:
    return make_evidence(
        metric_id=view.kpi_id,
        metric_name=view.md["kpi"]["name"],
        format=dict(view.md["kpi"]["format"]),
        template_ids=(view.template_id,),
        parameters=view.params,
        period=view.whole_period(),
        operation=op,
        value=value,
        unit=view.unit,
        caveats=view.caveats(),
        quality=view.quality(),
        **kw,
    )


def _finish(
    method: Literal["additive", "rate_mix"],
    bundle: EvidenceBundle,
    *,
    common: dict[str, Any],
    v0: Evidence,
    v1: Evidence,
    delta: Decimal | None,
    rows: list[tuple[Subject, Decimal, Decimal | None, Decimal | None]],
    residual_value: Decimal | None,
    residual_label: str,
    top: int | None,
    quality: dict[str, Any],
) -> Decomposition:
    """rows: (subject, contribution, mix, rate). Builds evidence, residual and the finding."""
    unit = change_unit(v1.unit)
    total = bundle.add(
        make_evidence(
            **common,
            operation=f"decomposition_total:{method}",
            value=delta,
            unit=unit,
            inputs=(v0.id, v1.id),
            direction=_dir(delta),
            quality=quality,
        )
    )
    rows.sort(key=lambda t: (-abs(t[1]), t[0]))
    shown, rest = (rows[:top], rows[top:]) if top is not None else (rows, [])
    if rest:
        rest_sum = sum((t[1] for t in rest), Decimal(0))
        residual_value = rest_sum if residual_value is None else residual_value + rest_sum
    segments: list[SegmentChange] = []
    for subject, contrib, mix, rate in shown:
        c = {**common, "subject": subject, "quality": quality}
        change = bundle.add(
            make_evidence(
                **c,
                operation=f"segment_change:{method}",
                value=contrib,
                unit=unit,
                direction=_dir(contrib),
                inputs=(total.id,),
            )
        )
        share = bundle.add(
            make_evidence(
                **c,
                operation="share_of_change",
                value=divide(contrib, delta),
                unit="share",
                numerator=contrib,
                denominator=delta,
                inputs=(change.id, total.id),
            )
        )
        mix_ev = rate_ev = None
        if mix is not None and rate is not None:
            mix_ev = bundle.add(
                make_evidence(
                    **c, operation="mix_component", value=mix, unit=unit, inputs=(change.id,)
                )
            )
            rate_ev = bundle.add(
                make_evidence(
                    **c, operation="rate_component", value=rate, unit=unit, inputs=(change.id,)
                )
            )
        segments.append(SegmentChange(subject, change, share, mix_ev, rate_ev))
    residual = None
    if residual_value is not None:
        residual = bundle.add(
            make_evidence(
                **common,
                subject=(("group", residual_label),),
                operation=f"residual:{method}",
                value=residual_value,
                unit=unit,
                direction=_dir(residual_value),
                inputs=(total.id,),
                quality=quality,
            )
        )
    parts = sum((s.change.value or Decimal(0) for s in segments), Decimal(0)) + (
        residual_value or Decimal(0)
    )
    recon = Decimal(0) if delta is None else parts - delta
    ids = [v0.id, v1.id, total.id] + [
        e.id for s in segments for e in (s.change, s.share_of_change, s.mix, s.rate) if e
    ]
    if residual:
        ids.append(residual.id)
    bundle.record(
        Finding(
            "decomposition",
            tuple(ids),
            {
                "method": method,
                "previous": v0.id,
                "current": v1.id,
                "total_change": total.id,
                "segments": [
                    (
                        s.change.id,
                        s.share_of_change.id,
                        s.mix.id if s.mix else None,
                        s.rate.id if s.rate else None,
                    )
                    for s in segments
                ],
                "residual": residual.id if residual else None,
                "reconciliation_difference": str(recon),
            },
        )
    )
    return Decomposition(method, v0, v1, total, segments, residual, recon)


def _dir(v: Decimal | None) -> Any:
    if v is None:
        return "undetermined"
    return "increase" if v > 0 else "decrease" if v < 0 else "unchanged"


def _additive(
    cur: ResultView,
    prev: ResultView,
    bundle: EvidenceBundle,
    *,
    cur_total: Evidence | None,
    prev_total: Evidence | None,
    top: int | None,
) -> Decomposition:
    s1, s0 = _segments(cur), _segments(prev)

    def val(r: dict[str, Any]) -> Decimal:
        v = to_decimal(r.get("value"))
        if v is None:
            raise AnalysisError(
                "a segment value is not measurable; the change cannot be decomposed exactly"
            )
        return v

    partial = cur.partial or prev.partial
    quality: dict[str, Any] = {}
    if partial:
        if cur_total is None or prev_total is None:
            raise AnalysisError(
                "a partial seller list needs both period totals to decompose the change"
            )
        if cur_total.value is None or prev_total.value is None:
            raise AnalysisError("a period total is not measurable")
        keys = sorted(set(s1) & set(s0))
        v1_value, v0_value = cur_total.value, prev_total.value
        quality["partial_list"] = True
    else:
        keys = sorted(set(s1) | set(s0))
        absent = [k for k in keys if (k in s1) != (k in s0)]
        if absent:
            # complete additive breakdowns: a segment with no rows in a period summed to 0 there
            # (approved NULL handling: an empty period of a sum or count is 0)
            quality["segments_absent_in_one_period"] = len(absent)
        with localcontext(PRECISION):
            v1_value = sum((val(r) for r in s1.values()), Decimal(0))
            v0_value = sum((val(r) for r in s0.values()), Decimal(0))
        for given, computed, name in (
            (cur_total, v1_value, "current"),
            (prev_total, v0_value, "previous"),
        ):
            if given is not None and given.value != computed:
                quality[f"{name}_total_difference"] = str((given.value or 0) - computed)
    v1 = bundle.add(
        _value_evidence(
            cur, v1_value, "decomposition_value", inputs=(cur_total.id,) if cur_total else ()
        )
    )
    v0 = bundle.add(
        _value_evidence(
            prev, v0_value, "decomposition_value", inputs=(prev_total.id,) if prev_total else ()
        )
    )
    delta = v1_value - v0_value
    rows: list[tuple[Subject, Decimal, Decimal | None, Decimal | None]] = []
    for k in keys:
        a = val(s1[k]) if k in s1 else Decimal(0)
        b = val(s0[k]) if k in s0 else Decimal(0)
        rows.append((k, a - b, None, None))
    residual_value = delta - sum((t[1] for t in rows), Decimal(0)) if partial else None
    cav = ("measured_not_causal",) + (("partial_list",) if partial else ())
    return _finish(
        "additive",
        bundle,
        common=_common(cur, prev, cav),
        v0=v0,
        v1=v1,
        delta=delta,
        rows=rows,
        residual_value=residual_value,
        residual_label="all other sellers" if partial else "all other segments",
        top=top,
        quality=quality,
    )


def _rate_mix(
    cur: ResultView,
    prev: ResultView,
    bundle: EvidenceBundle,
    *,
    cur_total: Evidence | None,
    prev_total: Evidence | None,
    top: int | None,
) -> Decomposition:
    if not (cur.complete and prev.complete):
        raise AnalysisError(
            "a rate can only be decomposed over a complete breakdown (not a partial list)"
        )
    s1, s0 = _segments(cur), _segments(prev)

    def comps(r: dict[str, Any]) -> tuple[Decimal, Decimal]:
        n, d = to_decimal(r.get("numerator")), to_decimal(r.get("denominator"))
        if n is None or d is None:
            raise AnalysisError(
                "a segment is suppressed or not measurable; the rate cannot be decomposed exactly"
            )
        return n, d

    with localcontext(PRECISION):
        c1 = {k: comps(r) for k, r in s1.items()}
        c0 = {k: comps(r) for k, r in s0.items()}
        n1, d1 = (
            sum((n for n, _ in c1.values()), Decimal(0)),
            sum((d for _, d in c1.values()), Decimal(0)),
        )
        n0, d0 = (
            sum((n for n, _ in c0.values()), Decimal(0)),
            sum((d for _, d in c0.values()), Decimal(0)),
        )
        r1_all, r0_all = divide(n1, d1), divide(n0, d0)
        quality: dict[str, Any] = {}
        for given, computed, name in (
            (cur_total, r1_all, "current"),
            (prev_total, r0_all, "previous"),
        ):
            # PostgreSQL NUMERIC division keeps ~20 significant digits; this module keeps 50
            gap = (given.value or Decimal(0)) - (computed or Decimal(0)) if given else Decimal(0)
            if given is not None and abs(gap) > RATE_TOLERANCE:
                quality[f"{name}_total_difference"] = str(gap)
        v1 = bundle.add(
            _value_evidence(cur, r1_all, "decomposition_value", numerator=n1, denominator=d1)
        )
        v0 = bundle.add(
            _value_evidence(prev, r0_all, "decomposition_value", numerator=n0, denominator=d0)
        )
        if r1_all is None or r0_all is None:
            raise AnalysisError(
                "a period has no population (denominator 0): the rate change is not measurable"
            )
        delta = r1_all - r0_all
        rows: list[tuple[Subject, Decimal, Decimal | None, Decimal | None]] = []
        for k in sorted(set(c1) | set(c0)):
            nn1, dd1 = c1.get(k, (Decimal(0), Decimal(0)))
            nn0, dd0 = c0.get(k, (Decimal(0), Decimal(0)))
            w1, w0 = dd1 / d1, dd0 / d0
            r1, r0 = divide(nn1, dd1), divide(nn0, dd0)
            if r1 is None and r0 is None:
                rows.append((k, Decimal(0), Decimal(0), Decimal(0)))
                continue
            known = [x for x in (r1, r0) if x is not None]
            r1 = r1 if r1 is not None else known[0]
            r0 = r0 if r0 is not None else known[0]
            mix = (w1 - w0) * (r0 + r1) / 2
            rate = (r1 - r0) * (w0 + w1) / 2
            rows.append((k, mix + rate, mix, rate))
    cav = ("measured_not_causal", "pooled_ratio")
    return _finish(
        "rate_mix",
        bundle,
        common=_common(cur, prev, cav),
        v0=v0,
        v1=v1,
        delta=delta,
        rows=rows,
        residual_value=None,
        residual_label="all other segments",
        top=top,
        quality=quality,
    )
