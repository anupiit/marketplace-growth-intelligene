"""Deterministic analysis operations over approved template results (Phase 7D).

Inputs are :class:`~mgip.agent.semantic.service.TemplateResult` objects produced by the Phase 7C
templates through the Phase 7B executor. This module never queries the database and never
redefines a KPI: values, numerators and denominators come from the approved SQL; Python only
re-aggregates them with the rules the KPI definitions require:

* sums and counts add up; rates and means are POOLED (sum of numerators / sum of denominators),
  never averaged;
* a NULL (not measurable) value is never treated as 0: it is excluded and flagged, or the
  operation is refused;
* a partial list (the top N of many sellers) is never treated as complete.

Every result is an :class:`Evidence` item registered in an :class:`EvidenceBundle`.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from datetime import date
from decimal import Decimal, localcontext
from typing import Any, Literal

from mgip.agent.analysis.evidence import (
    PRECISION,
    AnalysisError,
    Direction,
    Evidence,
    EvidenceBundle,
    Finding,
    Period,
    Unit,
    change_unit,
    divide,
    exact,
    make_evidence,
    next_month,
    safe_text,
    to_decimal,
)
from mgip.agent.semantic.service import TemplateResult

MAX_N = 100
MONTHS_PER_QUARTER = 3
TEMPORAL_KEYS = ("month_start", "cohort_month", "snapshot_date")
# cancellation reasons share ONE denominator (all placed orders): their values add up to the rate
SHARED_DENOMINATOR_BREAKDOWNS = frozenset({"cancellation_reason"})
# units of each KPI's numerator and denominator (descriptive, from config/kpi_definitions.yaml)
COMPONENT_UNITS: dict[str, tuple[Unit, Unit | None]] = {
    "gmv": ("currency", None),
    "nmv": ("currency", None),
    "net_revenue": ("currency", None),
    "take_rate": ("currency", "currency"),
    "order_count": ("count", None),
    "aov": ("currency", "count"),
    "session_conversion_rate": ("count", "count"),
    "cart_abandonment_rate": ("count", "count"),
    "repeat_purchase_rate_90d": ("count", "count"),
    "cohort_retention_rate": ("count", "count"),
    "customer_nmv_12m": ("currency", "count"),
    "gross_margin_rate": ("currency", "currency"),
    "cancellation_rate": ("count", "count"),
    "return_rate": ("count", "count"),
    "on_time_delivery_rate": ("count", "count"),
    "avg_delivery_days": ("days", "count"),
    "seller_defect_rate": ("count", "count"),
}


# ------------------------------------------------------------------------------ result view
@dataclass(frozen=True)
class ResultView:
    """Read-only, typed access to one template result (rows are untrusted data)."""

    result: TemplateResult

    @property
    def md(self) -> Mapping[str, Any]:
        return self.result.metadata

    @property
    def records(self) -> list[dict[str, Any]]:
        return self.result.records()

    @property
    def template_id(self) -> str:
        return str(self.md["template_id"])

    @property
    def breakdown(self) -> str:
        return str(self.md["breakdown"])

    @property
    def kpi_id(self) -> str:
        return str(self.md["kpi"]["id"])

    @property
    def unit(self) -> Unit:
        unit: Unit = self.md["kpi"]["unit"]
        return unit

    @property
    def params(self) -> dict[str, Any]:
        return {k: v for k, v in self.md["parameters"].items() if v is not None}

    @property
    def key_columns(self) -> tuple[str, ...]:
        return tuple(self.md["key_columns"])

    @property
    def subject_keys(self) -> tuple[str, ...]:
        return tuple(k for k in self.key_columns if k not in TEMPORAL_KEYS)

    @property
    def is_additive(self) -> bool:
        """Sums and counts (KPIs without a denominator) or a shared-denominator breakdown.

        Decided by the KPI definition, never by the rows: a rate whose rows are all suppressed
        (NULL) must not be mistaken for a sum.
        """
        if self.breakdown in SHARED_DENOMINATOR_BREAKDOWNS:
            return True
        return COMPONENT_UNITS[self.kpi_id][1] is None

    @property
    def partial(self) -> bool:
        recs = self.records
        return (
            bool(recs)
            and "sellers_in_scope" in recs[0]
            and int(recs[0]["sellers_in_scope"]) > len(recs)
        )

    @property
    def complete(self) -> bool:
        return not self.md["truncated"] and not self.partial

    def quality(self) -> dict[str, Any]:
        q: dict[str, Any] = {"row_count": self.md["row_count"], "truncated": self.md["truncated"]}
        if self.partial:
            q["partial_list"] = True
        return q

    def caveats(self) -> tuple[str, ...]:
        extra = ("partial_list",) if self.partial else ()
        return tuple(c["id"] for c in self.md["caveats"]) + extra

    def whole_period(self) -> Period | None:
        p, ds = self.params, self.md["dataset"]
        first, snap = (
            date.fromisoformat(ds["window_start_date"]),
            date.fromisoformat(ds["snapshot_date"]),
        )
        if "snapshot_date" in self.md["parameters"]:
            recs = self.records
            d = recs[0].get("snapshot_date") if recs else None
            return Period.snapshot(
                d
                if isinstance(d, date)
                else date.fromisoformat(p.get("snapshot_date", ds["snapshot_date"]))
            )
        temporal = next((k for k in TEMPORAL_KEYS if k in self.key_columns), None)
        if temporal is not None:
            days = sorted(r[temporal] for r in self.records if isinstance(r.get(temporal), date))
            if days:
                return Period.span(days[0], Period.month(days[-1]).end or days[-1])
        for lo, hi in (
            ("period_start", "period_end"),
            ("month_from", "month_to"),
            ("cohort_from", "cohort_to"),
        ):
            if lo in self.md["parameters"]:
                start = date.fromisoformat(p[lo]) if lo in p else first
                end = date.fromisoformat(p[hi]) if hi in p else None
                if end is None:
                    return Period(
                        start, None, f"{start.isoformat()} onwards (full history)", "range"
                    )
                if hi in ("month_to", "cohort_to"):
                    end = Period.month(end).end or end
                return Period.span(start, end)
        return Period(
            first, None, f"full history from {first.isoformat()} (data to {snap.isoformat()})"
        )

    def row_period(self, rec: Mapping[str, Any]) -> Period | None:
        if isinstance(rec.get("month_start"), date):
            return Period.month(rec["month_start"])
        if isinstance(rec.get("cohort_month"), date):
            return Period.cohort(rec["cohort_month"])
        if isinstance(rec.get("snapshot_date"), date) and "snapshot_date" in self.key_columns:
            return Period.snapshot(rec["snapshot_date"])
        return self.whole_period()

    def subject(self, rec: Mapping[str, Any]) -> tuple[tuple[str, str], ...]:
        out = []
        for k in self.subject_keys:
            label = safe_text(rec.get(k))
            if k == "seller_id" and rec.get("seller_name") is not None:
                label = f"{safe_text(rec['seller_name'])} (seller {safe_text(rec[k])})"
            out.append((k, label))
        return tuple(out)


def attach(bundle: EvidenceBundle, result: TemplateResult) -> ResultView:
    """Register a template result's definition, caveat texts, source and notes in the bundle."""
    view = ResultView(result)
    md = view.md
    bundle.definitions.setdefault(
        view.kpi_id,
        {"name": md["kpi"]["name"], "direction": md["kpi"]["direction"], **md["definition"]},
    )
    for c in md["caveats"]:
        bundle.caveat_texts[c["id"]] = c["text"]  # the catalog wording is authoritative
    bundle.sources[view.template_id + "|" + _params_key(view.params)] = {
        "template_id": view.template_id,
        "parameters": view.params,
        "time_basis": md["time_basis"]["description"],
        "row_count": md["row_count"],
        "truncated": md["truncated"],
        "executed_sql": md["executed_sql"],
        "dataset_run_id": md["dataset"]["dataset_run_id"],
    }
    for n in md["notes"]:
        if n not in bundle.notes:
            bundle.notes.append(n)
    return view


def _params_key(params: Mapping[str, Any]) -> str:
    return ",".join(f"{k}={params[k]}" for k in sorted(params))


def _base(view: ResultView) -> dict[str, Any]:
    return {
        "metric_id": view.kpi_id,
        "metric_name": view.md["kpi"]["name"],
        "format": dict(view.md["kpi"]["format"]),
        "template_ids": (view.template_id,),
        "parameters": view.params,
        "caveats": view.caveats(),
    }


def _row_evidence(view: ResultView, rec: Mapping[str, Any], op: str, **extra: Any) -> Evidence:
    kw = _base(view) | {
        "operation": op,
        "value": to_decimal(rec.get("value")),
        "unit": view.unit,
        "period": view.row_period(rec),
        "subject": view.subject(rec),
        "numerator": to_decimal(rec.get("numerator"), "numerator"),
        "denominator": to_decimal(rec.get("denominator"), "denominator"),
        "quality": view.quality(),
    }
    kw.update(extra)
    return make_evidence(**kw)


# ------------------------------------------------------------------------------ A. basic
@exact
def kpi_value(result: TemplateResult, bundle: EvidenceBundle) -> Evidence:
    """The single value of a one-row result (a KPI total, or a filtered breakdown)."""
    view = attach(bundle, result)
    recs = view.records
    if len(recs) != 1:
        raise AnalysisError(
            f"{view.template_id} returned {len(recs)} rows; a single KPI value needs exactly one "
            "(no rows means not measurable, not zero)"
        )
    ev = bundle.add(_row_evidence(view, recs[0], "value"))
    bundle.record(Finding("value", (ev.id,)))
    return ev


@exact
def row_values(result: TemplateResult, bundle: EvidenceBundle) -> list[Evidence]:
    """One evidence item per row (a breakdown or a series), in result order."""
    view = attach(bundle, result)
    return [bundle.add(_row_evidence(view, r, "row_value")) for r in view.records]


Aggregate = Literal["sum", "min", "max", "mean", "count", "count_distinct"]


@exact
def aggregate(
    result: TemplateResult, bundle: EvidenceBundle, how: Aggregate, column: str = "value"
) -> Evidence:
    """Aggregate over the rows of a result, only where the KPI definition allows it."""
    view = attach(bundle, result)
    recs = view.records
    base = _base(view) | {"period": view.whole_period(), "quality": view.quality()}
    if how == "count":
        return bundle.add(
            make_evidence(**base, operation="count_rows", value=Decimal(len(recs)), unit="count")
        )
    if how == "count_distinct":
        if column not in view.key_columns:
            raise AnalysisError(f"count_distinct is only allowed on a key column, not {column}")
        n = len({r.get(column) for r in recs if r.get(column) is not None})
        return bundle.add(
            make_evidence(
                **base, operation=f"count_distinct:{column}", value=Decimal(n), unit="count"
            )
        )
    present = [(r, to_decimal(r.get(column), column)) for r in recs]
    values = [(r, v) for r, v in present if v is not None]
    excluded = len(present) - len(values)
    quality = base.pop("quality") | ({"excluded_rows": excluded} if excluded else {})
    caveats = base.pop("caveats") + (("excluded_rows",) if excluded else ())
    if not values:
        raise AnalysisError(f"no measurable {column} values to {how}")
    if how in ("min", "max"):
        sort = view.params.get("sort")
        if view.partial and ((how == "min") == (sort != "lowest")):
            raise AnalysisError(
                f"the {how} of a partial {sort or 'ranked'} list is not the {how} of all sellers"
            )
        pick = min if how == "min" else max
        target = pick(v for _, v in values)
        hits = [r for r, v in values if v == target]
        q = quality | ({"ties": len(hits)} if len(hits) > 1 else {})
        rec = hits[0]
        return bundle.add(
            make_evidence(
                **base | {"period": view.row_period(rec)},
                operation=how,
                value=target,
                unit=view.unit,
                subject=view.subject(rec),
                numerator=to_decimal(rec.get("numerator")),
                denominator=to_decimal(rec.get("denominator")),
                quality=q,
                caveats=caveats,
            )
        )
    if not view.is_additive:
        raise AnalysisError(
            f"{how} of {view.kpi_id} values is not allowed: a rate or mean must be pooled "
            "(use pooled_ratio)"
        )
    if not view.complete:
        raise AnalysisError(f"cannot {how} a partial or truncated result")
    with localcontext(PRECISION):
        total = sum((v for _, v in values), Decimal(0))
        value = total if how == "sum" else total / len(values)
    unit: Unit = view.unit if (how == "sum" or view.unit != "count") else "number"
    return bundle.add(
        make_evidence(
            **base, operation=how, value=value, unit=unit, quality=quality, caveats=caveats
        )
    )


@exact
def pooled_ratio(
    result: TemplateResult, bundle: EvidenceBundle, rows: Iterable[Mapping[str, Any]] | None = None
) -> Evidence:
    """A rate / mean over several rows: SUM(numerator) / SUM(denominator), as the KPI defines it."""
    view = attach(bundle, result)
    if not view.complete:
        raise AnalysisError("cannot pool a partial or truncated result")
    recs: list[Mapping[str, Any]] = list(rows) if rows is not None else list(view.records)
    return bundle.add(_pool(view, recs, view.whole_period()))


def _pool(view: ResultView, recs: list[Mapping[str, Any]], period: Period | None) -> Evidence:
    pairs = [(to_decimal(r.get("numerator")), to_decimal(r.get("denominator"))) for r in recs]
    used = [(n, d) for n, d in pairs if n is not None and d is not None]
    excluded = len(pairs) - len(used)
    if view.breakdown in SHARED_DENOMINATOR_BREAKDOWNS:
        dens = {d for _, d in used}
        num = sum((n for n, _ in used), Decimal(0))
        den = dens.pop() if len(dens) == 1 else None
        if dens:
            raise AnalysisError(
                "rows of a shared-denominator breakdown disagree on the denominator"
            )
    elif view.is_additive:
        raise AnalysisError(f"{view.kpi_id} is a sum; use aggregate('sum') instead of pooling")
    else:
        num = sum((n for n, _ in used), Decimal(0))
        den = sum((d for _, d in used), Decimal(0))
    q = (
        view.quality()
        | {"rows_pooled": len(used)}
        | ({"excluded_rows": excluded} if excluded else {})
    )
    cav = view.caveats() + ("pooled_ratio",) + (("excluded_rows",) if excluded else ())
    return make_evidence(
        **_base(view) | {"caveats": cav},
        operation="pooled_ratio",
        value=divide(num, den) if used else None,
        unit=view.unit,
        period=period,
        numerator=num if used else None,
        denominator=den if used else None,
        quality=q,
    )


# ------------------------------------------------------------------------------ B. periods
@dataclass(frozen=True)
class Comparison:
    current: Evidence
    previous: Evidence
    absolute: Evidence
    relative: Evidence

    @property
    def direction(self) -> Direction:
        return self.absolute.direction or "undetermined"


def _direction(delta: Decimal | None) -> Direction:
    if delta is None:
        return "undetermined"
    return "increase" if delta > 0 else "decrease" if delta < 0 else "unchanged"


def _assessment(direction: Direction, kpi_direction: str | None) -> Any:
    if direction in ("unchanged", "undetermined") or kpi_direction is None:
        return "neutral"
    good = (direction == "increase") == (kpi_direction == "higher_is_better")
    return "improvement" if good else "deterioration"


@exact
def compare(
    current: Evidence, previous: Evidence, bundle: EvidenceBundle, *, record: bool = True
) -> Comparison:
    """Absolute and relative change between two values of the same metric."""
    if current.metric_id != previous.metric_id or current.unit != previous.unit:
        raise AnalysisError("only values of the same metric and unit can be compared")
    bundle.add(current)
    bundle.add(previous)
    cur, prev = current.value, previous.value
    delta = None if cur is None or prev is None else cur - prev
    rel = divide(delta, abs(prev)) if prev is not None and delta is not None else None
    direction = _direction(delta)
    kpi_dir = bundle.definitions.get(current.metric_id, {}).get("direction")
    period = (
        Period.between(previous.period, current.period)
        if current.period and previous.period
        else None
    )
    subject = current.subject if current.subject == previous.subject else ()
    quality: dict[str, Any] = {}
    for ev in (current, previous):
        for k, v in ev.quality.items():
            if v and k != "row_count":
                quality[k] = v
    if prev == 0:
        quality["previous_is_zero"] = True
    common = {
        "metric_id": current.metric_id,
        "metric_name": current.metric_name,
        "format": current.format,
        "template_ids": tuple(dict.fromkeys(current.template_ids + previous.template_ids)),
        "parameters": {},
        "period": period,
        "subject": subject,
        "inputs": (previous.id, current.id),
        "direction": direction,
        "assessment": _assessment(direction, kpi_dir),
        "quality": quality,
        "caveats": tuple(dict.fromkeys(current.caveats + previous.caveats)),
    }
    absolute = bundle.add(
        make_evidence(**common, operation="change_abs", value=delta, unit=change_unit(current.unit))
    )
    relative = bundle.add(
        make_evidence(**common, operation="change_pct", value=rel, unit="percent_change")
    )
    comp = Comparison(current, previous, absolute, relative)
    if record:
        bundle.record(Finding("comparison", (current.id, previous.id, absolute.id, relative.id)))
    return comp


@dataclass(frozen=True)
class Trend:
    points: list[Evidence]
    changes: list[Comparison]
    missing: list[str]
    counts: dict[str, Evidence]
    overall: Comparison | None
    largest_increase: Evidence | None
    largest_decrease: Evidence | None


def _expected_months(first: date, last: date) -> list[date]:
    out, d = [], first
    while d <= last:
        out.append(d)
        d = next_month(d)
    return out


@exact
def trend(  # noqa: PLR0912, PLR0915 (series assembly, gaps, quarters and summary in one place)
    result: TemplateResult, bundle: EvidenceBundle, grain: Literal["month", "quarter"] = "month"
) -> Trend:
    """Monthly or quarterly series with period-over-period changes, gaps and growth summary."""
    view = attach(bundle, result)
    key = next((k for k in TEMPORAL_KEYS if k in view.key_columns), None)
    if key is None or view.subject_keys:
        raise AnalysisError(f"{view.template_id} is not a single time series")
    if grain == "quarter" and key == "snapshot_date":
        raise AnalysisError(
            "snapshots are point-in-time values; they cannot be pooled into quarters"
        )
    if not view.complete:
        raise AnalysisError("cannot build a trend from a truncated result")
    recs = sorted((r for r in view.records if isinstance(r.get(key), date)), key=lambda r: r[key])
    if not recs:
        raise AnalysisError("the series is empty (no rows): nothing is measurable")
    months = [r[key] for r in recs]
    missing_months = [m for m in _expected_months(months[0], months[-1]) if m not in set(months)]
    missing = [f"{m:%Y-%m}" for m in missing_months]
    cav_extra = ("missing_periods",) if missing else ()

    points: list[Evidence] = []
    adjacent: list[bool] = []
    if grain == "month":
        prev_m: date | None = None
        for r in recs:
            ev = _row_evidence(view, r, "period_value", caveats=view.caveats() + cav_extra)
            points.append(bundle.add(ev))
            adjacent.append(
                prev_m is not None and _expected_months(prev_m, r[key])[1:2] == [r[key]]
            )
            prev_m = r[key]
    else:
        groups: dict[tuple[int, int], list[Mapping[str, Any]]] = defaultdict(list)
        for r in recs:
            groups[(r[key].year, (r[key].month - 1) // 3 + 1)].append(r)
        prev_q: tuple[int, int] | None = None
        for (y, q), rows in sorted(groups.items()):
            period = Period.quarter(y, q)
            incomplete = len(rows) < MONTHS_PER_QUARTER
            if view.is_additive and view.breakdown not in SHARED_DENOMINATOR_BREAKDOWNS:
                vals = [to_decimal(r.get("value")) for r in rows]
                value = (
                    None
                    if any(v is None for v in vals)
                    else sum((v for v in vals if v is not None), Decimal(0))
                )
                ev = make_evidence(
                    **_base(view)
                    | {
                        "caveats": view.caveats()
                        + cav_extra
                        + (("incomplete_period",) if incomplete else ())
                    },
                    operation="quarter_sum",
                    value=value,
                    unit=view.unit,
                    period=period,
                    numerator=value,
                    quality=view.quality()
                    | {"months": len(rows)}
                    | ({"incomplete_period": True} if incomplete else {}),
                )
            else:
                pooled = _pool(view, rows, period)
                ev = make_evidence(
                    **{
                        f: getattr(pooled, f)
                        for f in (
                            "metric_id",
                            "metric_name",
                            "format",
                            "template_ids",
                            "parameters",
                            "value",
                            "unit",
                            "period",
                            "numerator",
                            "denominator",
                        )
                    },
                    operation="quarter_pooled",
                    quality=dict(pooled.quality)
                    | {"months": len(rows)}
                    | ({"incomplete_period": True} if incomplete else {}),
                    caveats=pooled.caveats
                    + cav_extra
                    + (("incomplete_period",) if incomplete else ()),
                )
            points.append(bundle.add(ev))
            adjacent.append(prev_q is not None and (prev_q[0] * 4 + prev_q[1] + 1 == y * 4 + q))
            prev_q = (y, q)

    changes: list[Comparison] = []
    not_adjacent = 0
    for i in range(1, len(points)):
        if adjacent[i]:
            changes.append(compare(points[i], points[i - 1], bundle, record=False))
        else:
            not_adjacent += 1
    tally = {"increase": 0, "decrease": 0, "unchanged": 0, "undetermined": not_adjacent}
    for c in changes:
        tally[c.direction] += 1
    base = _base(view) | {"period": view.whole_period(), "quality": view.quality()}
    counts = {
        d: bundle.add(
            make_evidence(
                **base | {"subject": (("direction", d),), "caveats": base["caveats"] + cav_extra},
                operation=f"trend_count:{grain}",
                value=Decimal(n),
                unit="count",
                inputs=tuple(c.absolute.id for c in changes),
            )
        )
        for d, n in tally.items()
    }
    overall = compare(points[-1], points[0], bundle, record=False) if len(points) > 1 else None
    measurable = [c for c in changes if c.absolute.value is not None]

    def extreme(direction: Direction) -> Evidence | None:
        cands = [c for c in measurable if c.direction == direction]
        if not cands:
            return None
        pick = (max if direction == "increase" else min)(cands, key=lambda c: c.absolute.value)  # type: ignore[arg-type,return-value]
        a = pick.absolute
        return bundle.add(
            make_evidence(
                **{
                    f: getattr(a, f)
                    for f in (
                        "metric_id",
                        "metric_name",
                        "format",
                        "template_ids",
                        "parameters",
                        "period",
                        "value",
                        "unit",
                        "direction",
                        "assessment",
                        "quality",
                        "caveats",
                    )
                },
                operation=f"largest_{direction}",
                inputs=(a.id,),
            )
        )

    largest_inc, largest_dec = extreme("increase"), extreme("decrease")
    ids = [p.id for p in points] + [e.id for e in counts.values()]
    if overall:
        ids += [overall.absolute.id, overall.relative.id]
    ids += [e.id for e in (largest_inc, largest_dec) if e]
    bundle.record(
        Finding(
            "trend",
            tuple(ids),
            {
                "grain": grain,
                "points": [p.id for p in points],
                "changes": [(c.absolute.id, c.relative.id) for c in changes],
                "missing": missing,
                "counts": {d: e.id for d, e in counts.items()},
                "overall": (overall.absolute.id, overall.relative.id) if overall else None,
                "first": points[0].id,
                "last": points[-1].id,
                "largest_increase": largest_inc.id if largest_inc else None,
                "largest_decrease": largest_dec.id if largest_dec else None,
            },
        )
    )
    return Trend(points, changes, missing, counts, overall, largest_inc, largest_dec)


# ------------------------------------------------------------------------------ C. ranking
@exact
def rank(
    result: TemplateResult,
    bundle: EvidenceBundle,
    n: int,
    order: Literal["top", "bottom"] = "top",
) -> list[Evidence]:
    """Top/bottom N with competition ranking (ties share a rank; ties at the cut-off kept)."""
    if not 1 <= n <= MAX_N:
        raise AnalysisError("n must be between 1 and 100")
    view = attach(bundle, result)
    if not view.subject_keys:
        raise AnalysisError(f"{view.template_id} has nothing to rank (no breakdown dimension)")
    sort = view.params.get("sort")
    if view.partial and (order == "bottom") != (sort == "lowest"):
        raise AnalysisError(
            f"the result is the {sort} part of the sellers only; a {order}-N ranking needs a "
            f"query sorted '{'lowest' if order == 'bottom' else 'highest'}'"
        )
    if view.md["truncated"]:
        raise AnalysisError("cannot rank a truncated result")
    rows = [(r, to_decimal(r.get("value"))) for r in view.records]
    valued = [(r, v) for r, v in rows if v is not None]
    excluded = len(rows) - len(valued)
    valued.sort(key=lambda rv: (rv[1] if order == "bottom" else -rv[1], view.subject(rv[0])))
    out: list[Evidence] = []
    position, last = 0, None
    for i, (r, v) in enumerate(valued, start=1):
        if v != last:
            position, last = i, v
        if position > n:
            break
        q = view.quality() | {"order": order} | ({"excluded_rows": excluded} if excluded else {})
        cav = view.caveats() + (("excluded_rows",) if excluded else ())
        out.append(
            bundle.add(
                _row_evidence(view, r, f"rank_{order}", rank=position, quality=q, caveats=cav)
            )
        )
    ties = len(out) > n or len({e.rank for e in out}) < len(out)
    bundle.record(
        Finding(
            "ranking",
            tuple(e.id for e in out),
            {
                "order": order,
                "n": n,
                "ties": ties,
                "dimension": view.subject_keys,
                "partial": view.partial,
            },
        )
    )
    return out


# ------------------------------------------------------------------------------ C. contribution
@dataclass(frozen=True)
class Contribution:
    part: Evidence
    share: Evidence
    cumulative: Evidence


@exact
def contribution(  # noqa: PLR0912 (one branch per measure / completeness case)
    result: TemplateResult,
    bundle: EvidenceBundle,
    measure: Literal["value", "numerator", "denominator"] | None = None,
    total: Evidence | None = None,
) -> list[Contribution]:
    """Each segment's share of the total, sorted largest first, with cumulative shares.

    Sums contribute their values. A rate contributes only through its pooled components: pass
    measure='numerator' (e.g. share of returned lines) or 'denominator' (share of the population).
    A rate itself is not additive and is refused, except a shared-denominator breakdown
    (cancellation reasons), whose values add up to the rate.
    """
    view = attach(bundle, result)
    if not view.subject_keys:
        raise AnalysisError(f"{view.template_id} has no segments")
    measure = measure or "value"
    if measure == "value" and not view.is_additive:
        raise AnalysisError(
            f"{view.kpi_id} is a rate/mean and not additive; use measure='numerator' or "
            "'denominator' (pooled components)"
        )
    num_unit, den_unit = COMPONENT_UNITS[view.kpi_id]
    unit: Unit = (
        view.unit
        if measure == "value"
        else num_unit
        if measure == "numerator"
        else (den_unit or view.unit)
    )
    rows = [(r, to_decimal(r.get(measure), measure)) for r in view.records]
    parts = [(r, v) for r, v in rows if v is not None]
    excluded = len(rows) - len(parts)
    parts_sum = sum((v for _, v in parts), Decimal(0))
    q_extra: dict[str, Any] = {"measure": measure}
    if excluded:
        q_extra["excluded_rows"] = excluded
    if total is not None:
        if total.metric_id != view.kpi_id:
            raise AnalysisError("the total belongs to another metric")
        total_value = {
            "value": total.value,
            "numerator": total.numerator,
            "denominator": total.denominator,
        }[measure]
        if total_value is None:
            raise AnalysisError(f"the total has no {measure}")
        if view.complete and parts_sum != total_value:
            q_extra["reconciliation_difference"] = str(total_value - parts_sum)
    elif view.complete:
        total_value = parts_sum
    else:
        raise AnalysisError("a partial list needs the KPI total to compute shares")
    if any(v < 0 for _, v in parts):
        q_extra["negative_parts"] = True
    if total_value == 0:
        q_extra["total_is_zero"] = True
    base = _base(view)
    cav = base.pop("caveats") + ("measured_not_causal",) + (("excluded_rows",) if excluded else ())
    parts.sort(key=lambda rv: (-rv[1], view.subject(rv[0])))
    items: list[tuple[tuple[tuple[str, str], ...], Decimal, Mapping[str, Any] | None]] = [
        (view.subject(r), v, r) for r, v in parts
    ]
    if view.partial:
        items.append(((("group", "all other sellers"),), total_value - parts_sum, None))
    out: list[Contribution] = []
    running = Decimal(0)
    for subject, v, r in items:
        running += v
        period = view.row_period(r) if r is not None else view.whole_period()
        common = base | {
            "period": period,
            "subject": subject,
            "quality": view.quality() | q_extra,
            "caveats": cav,
        }
        part = bundle.add(make_evidence(**common, operation=f"part:{measure}", value=v, unit=unit))
        share = bundle.add(
            make_evidence(
                **common,
                operation=f"share:{measure}",
                value=divide(v, total_value),
                unit="share",
                numerator=v,
                denominator=total_value,
                inputs=(part.id,),
            )
        )
        cumulative = bundle.add(
            make_evidence(
                **common,
                operation=f"cumulative_share:{measure}",
                value=divide(running, total_value),
                unit="share",
                numerator=running,
                denominator=total_value,
                inputs=(share.id,),
            )
        )
        out.append(Contribution(part, share, cumulative))
    bundle.record(
        Finding(
            "contribution",
            tuple(e.id for c in out for e in (c.part, c.share, c.cumulative)),
            {"measure": measure, "dimension": view.subject_keys, "partial": view.partial},
        )
    )
    return out
