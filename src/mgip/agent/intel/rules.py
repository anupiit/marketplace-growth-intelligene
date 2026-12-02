"""The seven deterministic insight rules of Phase 9B.

Definitions: docs/AI_ANALYST.md ("Business insights").

Every rule:

* asks for its data as :class:`~mgip.agent.llm.schemas.IntentProposal` objects. The approved
  resolver (``mgip.agent.graph.intent.resolve``) turns them into template calls, so a rule can only
  ever use an approved template, breakdown and filter. A proposal the catalog refuses makes the rule
  ``unavailable``; it is never worked around;
* computes evidence ONLY with the Phase 7D operations (``kpi_value``, ``compare``, ``row_values``,
  ``contribution``, ``explain_change``) into the engine's own bundle. The few derived values a rule
  needs (a gap of two relative changes, a median of monthly values, sums of decomposition
  components, the size of the top group) are recorded as evidence items with their inputs, so
  every number shown is traceable;
* compares evidence with the versioned thresholds of ``config/insight_rules.yaml``. These are
  business materiality screens, NOT statistical significance tests;
* states observations, measured contributions, hypotheses and next investigations separately, with
  placeholders only and no causal wording (checked by the unchanged 7D verifier).
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from datetime import date
from decimal import Decimal
from statistics import median
from typing import Any

from mgip.agent.analysis import ops
from mgip.agent.analysis.decomposition import Decomposition, explain_change
from mgip.agent.analysis.evidence import (
    AnalysisError,
    Evidence,
    EvidenceBundle,
    Period,
    exact,
    make_evidence,
    to_decimal,
)
from mgip.agent.analysis.ops import Comparison
from mgip.agent.intel.config import InsightConfig, RateThresholds
from mgip.agent.intel.model import Investigation, PeriodPair, Statement
from mgip.agent.llm.schemas import IntentProposal, PeriodProposal
from mgip.agent.semantic.service import TemplateResult

HUNDRED = Decimal(100)
DECEMBER = 12


class NotApplicable(Exception):  # noqa: N818 (a rule outcome, not an error condition)
    """The rule does not judge this kind of period (e.g. I04/I05 on a month, correction P2)."""

    def __init__(self, reason: str) -> None:
        super().__init__(reason)
        self.reason = reason


class NotAssessed(Exception):  # noqa: N818 (a rule outcome, not an error condition)
    """The data cannot support a judgement (missing, unmeasurable or below a minimum population)."""

    def __init__(self, reason: str) -> None:
        super().__init__(reason)
        self.reason = reason


Measures = dict[str, str]


@dataclass(frozen=True)
class NotFired:
    reason: str
    measures: Measures = field(default_factory=dict)


@dataclass
class Found:
    """What a rule found, before the engine assembles and verifies the insight."""

    title: str
    kpis: tuple[str, ...]
    values: tuple[Evidence, ...]
    statements: list[Statement]
    limitations: tuple[str, ...]
    investigations: tuple[Investigation, ...]
    thresholds: tuple[tuple[str, str], ...]
    segments: tuple[str, ...] = ()
    provisional: bool = False
    measures: Measures = field(default_factory=dict)


Detection = Found | NotFired


@dataclass
class Ctx:
    rule_id: str
    pair: PeriodPair
    cfg: InsightConfig
    bundle: EvidenceBundle
    results: Mapping[str, TemplateResult]

    def result(self, key: str) -> TemplateResult:
        r = self.results.get(key)
        if r is None:
            raise NotAssessed(f"input '{key}' is missing")
        if r.metadata["row_count"] == 0:
            raise NotAssessed(f"no data for '{key}' (not zero: nothing to measure)")
        if r.metadata["truncated"]:
            raise NotAssessed(f"'{key}' was truncated")
        return r

    def optional(self, key: str) -> TemplateResult | None:
        r = self.results.get(key)
        if r is None or r.metadata["row_count"] == 0 or r.metadata["truncated"]:
            return None
        return r


# ---------------------------------------------------------------------------- small helpers
def P(ev: Evidence, field_name: str | None = None) -> str:  # noqa: N802 (mirrors compose._p)
    return "{{" + ev.id + (f".{field_name}" if field_name else "") + "}}"


def num(value: Decimal | None, scale: int = 1) -> str:
    """A judged quantity as text for diagnostics (rates in percentage points with scale=100)."""
    return "n/a" if value is None else str(round(value * scale, 4))


def pp(value: Decimal) -> Decimal:
    """Percentage points as a fraction (rates are stored as fractions)."""
    return value / HUNDRED


def derived(
    bundle: EvidenceBundle,
    base: Evidence,
    operation: str,
    value: Decimal | None,
    *,
    unit: Any,
    inputs: tuple[str, ...],
    name: str | None = None,
    period: Period | None = None,
) -> Evidence:
    """A value derived from evidence, recorded as evidence (inputs kept for traceability)."""
    return bundle.add(
        make_evidence(
            metric_id=base.metric_id,
            metric_name=name or base.metric_name,
            format=dict(base.format),
            template_ids=base.template_ids,
            parameters={},
            period=period if period is not None else base.period,
            operation=operation,
            value=value,
            unit=unit,
            inputs=inputs,
            caveats=base.caveats,
        )
    )


VERB = {"increase": "increased", "decrease": "decreased"}


def change_sentence(c: Comparison, *, subject: bool = False, relative: bool = True) -> str:
    a = c.absolute
    who = P(a, "metric") + (f" for {P(a, 'subject')}" if subject else "")
    p0, p1 = P(c.previous, "period"), P(c.current, "period")
    if a.direction == "unchanged":
        return f"{who} was unchanged at {P(c.current)} ({p0} and {p1}): a change of {P(a)}."
    rel = f" ({P(c.relative)})" if relative and c.relative.value is not None else ""
    verb = VERB.get(a.direction or "", "changed")
    return (
        f"{who} {verb} from {P(c.previous)} ({p0}) to {P(c.current)} ({p1}): "
        f"a change of {P(a)}{rel}."
    )


def compare_totals(ctx: Ctx, alias: str) -> Comparison:
    cur = ops.kpi_value(ctx.result(f"{alias}.main"), ctx.bundle)
    prev = ops.kpi_value(ctx.result(f"{alias}.previous"), ctx.bundle)
    return ops.compare(cur, prev, ctx.bundle, record=False)


def amount_material(c: Comparison, ctx: Ctx) -> bool:
    t = ctx.cfg.materiality.amount
    cur, prev, delta = c.current.value, c.previous.value, c.absolute.value
    name = c.current.metric_name
    if cur is None or prev is None or delta is None:
        raise NotAssessed(f"{name} is not measurable in both periods")
    if prev <= 0:
        raise NotAssessed(f"{name}: the comparison value is zero or negative (no relative change)")
    rel = c.relative.value
    if rel is None:  # unreachable when prev > 0; kept explicit rather than asserted
        raise NotAssessed(f"{name}: no relative change")
    larger = max(abs(cur), abs(prev))
    return abs(rel) >= t.min_relative_change and abs(delta) >= t.min_abs_share_of_larger * larger


def check_population(
    name: str, populations: tuple[Decimal | None, Decimal | None], minimum: int
) -> None:
    if any(p is None or p < minimum for p in populations):
        raise NotAssessed(f"{name}: population below the minimum of {minimum} in a period")


def rate_material(
    c: Comparison,
    t: RateThresholds,
    populations: tuple[Decimal | None, Decimal | None] | None = None,
) -> bool:
    name = c.current.metric_name
    if ops.COMPONENT_UNITS[c.current.metric_id][1] == "count":  # money denominators: no minimum
        pops = populations or (c.current.denominator, c.previous.denominator)
        check_population(name, pops, t.min_population)
    if c.current.value is None or c.previous.value is None or c.absolute.value is None:
        raise NotAssessed(f"{name} is not measurable in both periods")
    if c.relative.value is None:
        raise NotAssessed(f"{name}: the comparison rate is zero (no relative change)")
    return (
        abs(c.absolute.value) >= pp(t.min_abs_change_pp)
        and abs(c.relative.value) >= t.min_relative_change
    )


def any_immature(result: TemplateResult | None) -> bool:
    return result is not None and any(r.get("is_refund_mature") is False for r in result.records())


def _rows_by_subject(result: TemplateResult, bundle: EvidenceBundle) -> dict[Any, Evidence]:
    return {e.subject: e for e in ops.row_values(result, bundle)}


def _segment_of(d: Decomposition | None, subject: Any) -> Any:
    if d is None:
        return None
    return next((s for s in d.segments if s.subject == subject), None)


# ---------------------------------------------------------------------------- proposals
def _pp(start: date, end: date) -> PeriodProposal:
    return PeriodProposal(start=start.isoformat(), end=end.isoformat())


def cur_period(pair: PeriodPair) -> PeriodProposal:
    return _pp(pair.current_start, pair.current_end)


def prev_period(pair: PeriodPair) -> PeriodProposal:
    return _pp(pair.previous_start, pair.previous_end)


def compare(kpi: str, pair: PeriodPair) -> IntentProposal:
    return IntentProposal(
        intent="compare_periods",
        kpi=kpi,
        period=cur_period(pair),
        comparison_period=prev_period(pair),
    )


def explain(kpi: str, breakdown: Any, pair: PeriodPair, **kw: Any) -> IntentProposal:
    return IntentProposal(
        intent="explain_change",
        kpi=kpi,
        breakdown=breakdown,
        period=cur_period(pair),
        comparison_period=prev_period(pair),
        **kw,
    )


def trend(kpi: str, start: date, end: date) -> IntentProposal:
    return IntentProposal(intent="trend", kpi=kpi, period=_pp(start, end))


def months_before(d: date, n: int) -> date:
    m = d.year * 12 + d.month - 1 - n
    return date(m // 12, m % 12 + 1, 1)


def history_window(pair: PeriodPair, months: int) -> tuple[date, date]:
    """The ``months`` whole months before the current period starts."""
    first = pair.current_start.replace(day=1)
    return months_before(first, months), _month_end(months_before(first, 1))


def _month_end(d: date) -> date:
    nxt = date(d.year + (d.month == DECEMBER), d.month % DECEMBER + 1, 1)
    return date.fromordinal(nxt.toordinal() - 1)


# ---------------------------------------------------------------------------- I01
I01_LIMITS = (
    "GMV includes cancelled orders and returned items by definition and NMV does not; the gap "
    "between them is not an approved KPI and is not computed here.",
    "Cancellation and return rates are shown as movements over the same periods, not as causes.",
)


def _i01_context(ctx: Ctx, st: list[Statement], limits: list[str]) -> None:
    """Cancellation and return rates over the same periods: co-movements, never causes."""
    for alias in ("cancel", "returns"):
        if ctx.optional(f"{alias}.main") and ctx.optional(f"{alias}.previous"):
            c = compare_totals(ctx, alias)
            if c.current.value is None or c.previous.value is None:  # e.g. returns not yet mature
                limits.append(f"{c.current.metric_name} is not measurable in both periods yet, so "
                              "its movement is not shown.")  # fmt: skip
                continue
            st.append(Statement("observed", change_sentence(c)))


def _i01_next(ctx: Ctx) -> tuple[list[Statement], tuple[Investigation, ...]]:
    p = ctx.pair
    return [
        Statement(
            "hypothesis",
            "GMV counts cancelled orders and returned items while NMV does not, so movements "
            "in cancellations, returns, refunds or discounts can separate the measures; this "
            "check does not show which applies.",
        ),
        Statement("recommendation", "Compare the cancellation rate across these periods."),
        Statement("recommendation", "Compare the return rate across these periods."),
        Statement("recommendation", "Break the change in NMV down by product category."),
    ], (
        Investigation("Compare the cancellation rate", compare("cancellation_rate", p)),
        Investigation("Compare the return rate", compare("return_rate", p)),
        Investigation("NMV change by product category", explain("nmv", "top_category", p)),
    )


@exact
def detect_i01(ctx: Ctx) -> Detection:
    g, n = compare_totals(ctx, "gmv"), compare_totals(ctx, "nmv")
    if ctx.cfg.rules.I01.criterion == "nmv_gmv_ratio":
        return _i01_ratio(ctx, g, n)
    return _i01_gap(ctx, g, n)


def _i01_gap(ctx: Ctx, g: Comparison, n: Comparison) -> Detection:
    """Rules version 1 (kept for reproducibility): percentage-point gap of the relative changes."""
    gmv_mat, nmv_mat = amount_material(g, ctx), amount_material(n, ctx)
    if g.relative.value is None or n.relative.value is None:
        raise NotAssessed("GMV or NMV has no relative change")
    gap_value = g.relative.value - n.relative.value
    opposite = {g.direction, n.direction} == {"increase", "decrease"}
    threshold = ctx.cfg.rules.I01.min_relative_gap_pp or Decimal(0)
    gap_ok = abs(gap_value) >= pp(threshold)
    m = {"gmv_change_pct": num(g.relative.value, 100), "nmv_change_pct": num(n.relative.value, 100),
         "gap_pp": num(gap_value, 100)}  # fmt: skip
    if not ((opposite or gap_ok) and gmv_mat and nmv_mat):
        return NotFired(
            f"opposite directions={opposite}, relative-change gap material={gap_ok}, "
            f"GMV material={gmv_mat}, NMV material={nmv_mat}",
            m,
        )
    gap = derived(
        ctx.bundle,
        g.relative,
        "relative_change_gap",
        gap_value,
        unit="percentage_points",
        inputs=(g.relative.id, n.relative.id),
        name="GMV relative change minus NMV relative change",
    )
    st = [
        Statement("observed", change_sentence(g)),
        Statement("observed", change_sentence(n)),
        Statement(
            "observed",
            f"The relative change of {P(g.absolute, 'metric')} minus that of "
            f"{P(n.absolute, 'metric')} was {P(gap)}.",
        ),
    ]
    limits = list(I01_LIMITS)
    _i01_context(ctx, st, limits)
    nxt, inv = _i01_next(ctx)
    ta = ctx.cfg.materiality.amount
    return Found(
        title="GMV and NMV moved differently",
        kpis=("gmv", "nmv"),
        values=(g.current, g.previous, n.current, n.previous),
        statements=st + nxt,
        limitations=tuple(limits),
        investigations=inv,
        thresholds=(
            ("amount.min_relative_change", str(ta.min_relative_change)),
            ("amount.min_abs_share_of_larger", str(ta.min_abs_share_of_larger)),
            ("I01.min_relative_gap_pp", str(threshold)),
        ),
        provisional=any_immature(ctx.optional("nmv_months.main")),
        measures=m,
    )


I01_RATIO_LIMITS = (
    "NMV as a share of GMV is a ratio of two approved KPIs, used here only to compare the "
    "periods; it is not an approved KPI of its own.",
    "GMV includes cancelled orders and returned items by definition and NMV does not.",
    "Cancellation and return rates are shown as movements over the same periods, not as causes.",
)


def _share_of_gmv(ctx: Ctx, nmv: Evidence, gmv: Evidence) -> Evidence:
    """NMV / GMV of one period, as evidence with both inputs (undefined GMV: not assessed)."""
    if gmv.value is None or nmv.value is None:
        raise NotAssessed("GMV or NMV is not measurable: the NMV-to-GMV ratio is undefined")
    if gmv.value <= 0:
        raise NotAssessed("GMV is zero or negative: the NMV-to-GMV ratio is undefined")
    return derived(
        ctx.bundle,
        nmv,
        "nmv_to_gmv_ratio",
        nmv.value / gmv.value,
        unit="ratio",
        inputs=(nmv.id, gmv.id),
        name="NMV as a share of GMV",
    )


def _i01_ratio(ctx: Ctx, g: Comparison, n: Comparison) -> Detection:
    """Rules version 2 (approved correction P1): relative change of NMV / GMV."""
    r1 = _share_of_gmv(ctx, n.current, g.current)
    r0 = _share_of_gmv(ctx, n.previous, g.previous)
    rc = ops.compare(r1, r0, ctx.bundle, record=False)
    if r0.value is None or r0.value <= 0 or rc.relative.value is None:
        raise NotAssessed(
            "NMV was zero or negative in the comparison period: the relative change of the "
            "NMV-to-GMV ratio is undefined"
        )
    threshold = ctx.cfg.rules.I01.min_ratio_change or Decimal(0)
    m = {"gmv_change_pct": num(g.relative.value, 100), "nmv_change_pct": num(n.relative.value, 100),
         "ratio_current_pct": num(r1.value, 100), "ratio_previous_pct": num(r0.value, 100),
         "ratio_change_pct": num(rc.relative.value, 100)}  # fmt: skip
    if abs(rc.relative.value) < threshold:
        return NotFired("NMV relative to GMV changed by less than the threshold", m)
    st = [
        Statement("observed", change_sentence(rc)),
        Statement("observed", change_sentence(g)),
        Statement("observed", change_sentence(n)),
    ]
    limits = list(I01_RATIO_LIMITS)
    _i01_context(ctx, st, limits)
    nxt, inv = _i01_next(ctx)
    return Found(
        title="Net merchandise value changed relative to gross merchandise value",
        kpis=("gmv", "nmv"),
        values=(r1, r0, g.current, g.previous, n.current, n.previous),
        statements=st + nxt,
        limitations=tuple(limits),
        investigations=inv,
        thresholds=(("I01.criterion", "nmv_gmv_ratio"), ("I01.min_ratio_change", str(threshold))),
        provisional=any_immature(ctx.optional("nmv_months.main")),
        measures=m,
    )


def requests_i01(pair: PeriodPair, cfg: InsightConfig) -> list[tuple[str, IntentProposal]]:
    return [
        ("gmv", compare("gmv", pair)),
        ("nmv", compare("nmv", pair)),
        ("cancel", compare("cancellation_rate", pair)),
        ("returns", compare("return_rate", pair)),
        ("nmv_months", trend("nmv", pair.current_start, pair.current_end)),
    ]


# ---------------------------------------------------------------------------- I02
I02_LIMITS = (
    "Conversion is last-session (checkout) attribution and is a lower bound.",
    "'High' means at or above the median of the cart abandonment rate's own monthly values before "
    "the period; there is no external benchmark for synthetic data.",
    "The monthly median is a reference level computed from monthly rates; it is not a pooled KPI "
    "value.",
)


@exact
def detect_i02(ctx: Ctx) -> Detection:
    rt = ctx.cfg.materiality.rate
    conv = compare_totals(ctx, "conv")
    m = {"conversion_change_pp": num(conv.absolute.value, 100),
         "conversion_change_pct": num(conv.relative.value, 100)}  # fmt: skip
    if not (rate_material(conv, rt) and conv.absolute.assessment == "improvement"):
        return NotFired("session conversion did not improve materially", m)
    ab = compare_totals(ctx, "abandon")
    rate_material(ab, rt)  # population and measurability of cart abandonment
    not_improved = ab.absolute.assessment != "improvement"
    med_ev: Evidence | None = None
    high: bool | None = None
    hist = ctx.optional("abandon_hist.main")
    months = ctx.cfg.rules.I02.history_months
    if hist is not None:
        rows = [e for e in ops.row_values(hist, ctx.bundle) if e.value is not None and e.period]
        if len(rows) >= months:
            vals = [e.value for e in rows if e.value is not None]
            med_ev = derived(
                ctx.bundle,
                rows[0],
                "monthly_median",
                median(vals),
                unit="ratio",
                inputs=tuple(e.id for e in rows),
                name="Cart abandonment rate, median of monthly values",
                period=Period.span(
                    min(e.period.start for e in rows if e.period and e.period.start),
                    max(e.period.end for e in rows if e.period and e.period.end),
                ),
            )
            if ab.current.value is None or med_ev.value is None:
                raise NotAssessed("cart abandonment or its monthly median is not measurable")
            high = ab.current.value >= med_ev.value
    m |= {"abandonment_change_pp": num(ab.absolute.value, 100),
          "abandonment_current_pct": num(ab.current.value, 100),
          "abandonment_median_pct": num(med_ev.value if med_ev else None, 100)}  # fmt: skip
    if not not_improved and high is None:
        raise NotAssessed(
            "cart abandonment improved and its monthly history before the period is incomplete"
        )
    if not (not_improved or high):
        return NotFired("cart abandonment improved and is below its trailing monthly median", m)
    st = [
        Statement("observed", change_sentence(conv)),
        Statement("observed", change_sentence(ab)),
    ]
    if med_ev is not None:
        where = "at or above" if high else "below"
        st.append(
            Statement(
                "observed",
                f"{P(ab.current, 'metric')} for {P(ab.current, 'period')} was {P(ab.current)}, "
                f"{where} the median of its monthly values over {P(med_ev, 'period')} "
                f"({P(med_ev)}).",
            )
        )
    st += [
        Statement(
            "hypothesis",
            "Conversion and cart abandonment are measured on different session populations, so "
            "they can move independently; this check does not establish a link between them.",
        ),
        Statement("recommendation", "Break the change in conversion down by marketing channel."),
        Statement("recommendation", "Rank device types by cart abandonment for the period."),
    ]
    p = ctx.pair
    return Found(
        title="Conversion improved while cart abandonment did not improve or stayed high",
        kpis=("session_conversion_rate", "cart_abandonment_rate"),
        values=(conv.current, conv.previous, ab.current, ab.previous),
        statements=st,
        limitations=I02_LIMITS,
        investigations=(
            Investigation(
                "Conversion change by marketing channel",
                explain(
                    "session_conversion_rate", "session_dimension", p, session_dimension="channel"
                ),
            ),
            Investigation(
                "Cart abandonment by device type",
                IntentProposal(
                    intent="ranking",
                    kpi="cart_abandonment_rate",
                    breakdown="session_dimension",
                    session_dimension="device_type",
                    period=cur_period(p),
                    order="top",
                ),
            ),
        ),
        thresholds=(
            ("rate.min_abs_change_pp", str(rt.min_abs_change_pp)),
            ("rate.min_relative_change", str(rt.min_relative_change)),
            ("rate.min_population", str(rt.min_population)),
            ("I02.history_months", str(months)),
        ),
        measures=m,
    )


def requests_i02(pair: PeriodPair, cfg: InsightConfig) -> list[tuple[str, IntentProposal]]:
    start, end = history_window(pair, cfg.rules.I02.history_months)
    return [
        ("conv", compare("session_conversion_rate", pair)),
        ("abandon", compare("cart_abandonment_rate", pair)),
        ("abandon_hist", trend("cart_abandonment_rate", start, end)),
    ]


# ---------------------------------------------------------------------------- I03
I03_LIMITS = (
    "Concentration is the share of the top seller group only: seller rankings return a capped "
    "number of sellers, so whole-distribution measures (HHI, Gini) are not computed.",
    "The sellers in the top group can differ between the periods.",
)


def _top_group(ctx: Ctx, main: str, total: str) -> tuple[Evidence, list[ops.Contribution]]:
    c = ctx.cfg.rules.I03
    res = ctx.result(f"sellers.{main}")
    tot = ops.kpi_value(ctx.result(f"sellers.{total}"), ctx.bundle)
    recs = res.records()
    scope = int(recs[0].get("sellers_in_scope") or len(recs))
    if scope < c.min_sellers_in_scope or len(recs) < c.top_n:
        raise NotAssessed(f"fewer than {c.min_sellers_in_scope} sellers in scope")
    contribs = ops.contribution(res, ctx.bundle, None, tot)
    cum = contribs[c.top_n - 1].cumulative
    if cum.value is None:
        raise NotAssessed("GMV total is zero: no shares")
    return cum, contribs[: c.top_n]


@exact
def detect_i03(ctx: Ctx) -> Detection:
    c = ctx.cfg.rules.I03
    cum1, top1 = _top_group(ctx, "main", "total_current")
    cum0, _ = _top_group(ctx, "previous", "total_previous")
    chg = ops.compare(cum1, cum0, ctx.bundle, record=False)
    if cum1.value is None or chg.absolute.value is None:
        raise NotAssessed("the top-group share is not measurable")
    level = cum1.value >= c.min_share
    rising = chg.absolute.value >= pp(c.min_share_change_pp)
    m = {"top_share_current_pct": num(cum1.value, 100),
         "top_share_previous_pct": num(cum0.value, 100),
         "top_share_change_pp": num(chg.absolute.value, 100)}  # fmt: skip
    if not (level or rising):
        return NotFired("top-group share below the level threshold and not rising materially", m)
    n = derived(
        ctx.bundle,
        cum1,
        "top_group_size",
        Decimal(c.top_n),
        unit="count",
        inputs=(cum1.id, cum0.id),
        name="Sellers in the top group",
        period=None,
    )
    st = [
        Statement(
            "observed",
            f"The {P(n)} largest sellers by {P(cum1, 'metric')} accounted for {P(cum1)} of "
            f"{P(cum1, 'metric')} in {P(cum1, 'period')}.",
        ),
        Statement(
            "observed",
            f"In {P(cum0, 'period')}, the {P(n)} largest sellers accounted for {P(cum0)}.",
        ),
        Statement(
            "observed",
            f"The share of that group changed by {P(chg.absolute)} over "
            f"{P(chg.absolute, 'period')}.",
        ),
    ]
    st += [
        Statement(
            "measured",
            f"{P(x.part, 'subject')} accounted for {P(x.share)} of {P(x.part, 'metric')} "
            f"in {P(x.part, 'period')}.",
        )
        for x in top1[:3]
    ]
    st += [
        Statement(
            "hypothesis",
            "Seller concentration can reflect assortment, seller size or onboarding patterns in "
            "the generated data; this check does not establish which.",
        ),
        Statement("recommendation", "Break the change in GMV down by seller."),
        Statement("recommendation", "Compare GMV shares across product categories for the period."),
    ]
    p = ctx.pair
    return Found(
        title="Seller GMV concentration is high or rising",
        kpis=("gmv",),
        values=(cum1, cum0),
        statements=st,
        limitations=I03_LIMITS,
        investigations=(
            Investigation("GMV change by seller", explain("gmv", "seller", p)),
            Investigation(
                "GMV shares by product category",
                IntentProposal(
                    intent="contribution", kpi="gmv", breakdown="top_category", period=cur_period(p)
                ),
            ),
        ),
        thresholds=(
            ("I03.top_n", str(c.top_n)),
            ("I03.min_share", str(c.min_share)),
            ("I03.min_share_change_pp", str(c.min_share_change_pp)),
            ("I03.min_sellers_in_scope", str(c.min_sellers_in_scope)),
        ),
        segments=tuple(x.part.subject_label for x in top1[:3]),
        measures=m,
    )


def requests_i03(pair: PeriodPair, cfg: InsightConfig) -> list[tuple[str, IntentProposal]]:
    return [("sellers", explain("gmv", "seller", pair))]


# ---------------------------------------------------------------------------- I04 / I05
@dataclass(frozen=True)
class SegmentRule:
    rule_id: str
    alias: str
    noun: str
    title: str
    limitations: tuple[str, ...]
    hypothesis: str
    investigations: Callable[[PeriodPair, str], tuple[Investigation, ...]]
    recommendations: tuple[str, ...] = field(default_factory=tuple)


@exact
def detect_segments(ctx: Ctx, spec: SegmentRule) -> Detection:
    b, st_cfg = ctx.bundle, ctx.cfg.materiality.segment_rate
    min_days = getattr(ctx.cfg.rules, spec.rule_id).min_period_days
    pr = ctx.pair
    days = (
        min((pr.current_end - pr.current_start).days, (pr.previous_end - pr.previous_start).days)
        + 1
    )
    if days < min_days:
        raise NotApplicable(
            f"{spec.rule_id} judges periods of at least {min_days} days (quarterly or longer); "
            f"this comparison covers {days} days"
        )
    cur_r, prev_r = ctx.result(f"{spec.alias}.main"), ctx.result(f"{spec.alias}.previous")
    cur, prev = _rows_by_subject(cur_r, b), _rows_by_subject(prev_r, b)
    assessed, adverse = 0, list[Comparison]()
    worst: Decimal | None = None  # the largest deterioration among assessed segments
    for subj in sorted(cur.keys() & prev.keys()):
        c, p = cur[subj], prev[subj]
        if c.value is None or p.value is None:
            continue
        try:
            check_population(c.metric_name, (c.denominator, p.denominator), st_cfg.min_population)
        except NotAssessed:
            continue
        assessed += 1
        cmp = ops.compare(c, p, b, record=False)
        delta = cmp.absolute.value
        if cmp.absolute.assessment == "deterioration" and delta is not None:
            worst = abs(delta) if worst is None else max(worst, abs(delta))
        if (
            cmp.absolute.assessment == "deterioration"
            and delta is not None
            and abs(delta) >= pp(st_cfg.min_abs_change_pp)
        ):
            adverse.append(cmp)
    if assessed == 0:
        raise NotAssessed(f"no {spec.noun} has the minimum population in both periods")
    m = {"segments_assessed": str(assessed),
         "segments_skipped": str(len(cur.keys() | prev.keys()) - assessed),
         "largest_deterioration_pp": num(worst, 100),
         "smallest_flagged_population": num(min(
             (d for x in adverse for d in (x.current.denominator, x.previous.denominator)
              if d is not None), default=None))}  # fmt: skip
    if not adverse:
        return NotFired(f"no {spec.noun} deteriorated materially ({assessed} assessed)", m)
    adverse.sort(key=lambda x: (-abs(x.absolute.value or Decimal(0)), x.absolute.subject))
    try:
        d: Decomposition | None = explain_change(cur_r, prev_r, b)
    except AnalysisError:  # suppressed / unmeasurable segment: no exact decomposition
        d = None
    st = [Statement("observed", change_sentence(x, subject=True, relative=False)) for x in adverse]
    for x in adverse:
        seg = _segment_of(d, x.absolute.subject)
        if d is not None and seg is not None and seg.mix is not None and seg.rate is not None:
            st.append(
                Statement(
                    "measured",
                    f"{P(seg.change, 'subject')} accounted for {P(seg.change)} of the change in "
                    f"the pooled rate ({P(d.total_change)}): within-{spec.noun} rate component "
                    f"{P(seg.rate)}, mix component {P(seg.mix)}.",
                )
            )
    st.append(Statement("hypothesis", spec.hypothesis))
    st += [Statement("recommendation", r) for r in spec.recommendations]
    first = adverse[0].absolute.subject_label
    return Found(
        title=spec.title,
        kpis=(adverse[0].current.metric_id,),
        values=tuple(e for x in adverse for e in (x.current, x.previous)),
        statements=st,
        limitations=spec.limitations
        + (
            ()
            if d is not None
            else (
                "An exact rate/mix decomposition was not possible "
                "(a segment is suppressed or not measurable).",
            )
        ),
        investigations=spec.investigations(ctx.pair, adverse[0].absolute.subject[0][1]),
        thresholds=(
            ("segment_rate.min_abs_change_pp", str(st_cfg.min_abs_change_pp)),
            ("segment_rate.min_population", str(st_cfg.min_population)),
        ),
        segments=tuple(x.absolute.subject_label for x in adverse) or (first,),
        measures=m,
    )


I04 = SegmentRule(
    rule_id="I04",
    alias="carrier",
    noun="carrier",
    title="On-time delivery deteriorated for some carriers",
    limitations=(
        "On-time delivery counts due shipments by promised date; a shipment can carry several "
        "categories, so the rate is not split by category.",
    ),
    hypothesis=(
        "Carrier results can differ with routes, shipping methods or volume mix; this check does "
        "not establish which applies."
    ),
    recommendations=(
        "Break the change in average delivery days down by carrier.",
        "Break the change in on-time delivery down by shipping method.",
    ),
    investigations=lambda p, _s: (
        Investigation(
            "Delivery days change by carrier", explain("avg_delivery_days", "carrier", p)
        ),
        Investigation(
            "On-time change by shipping method",
            explain("on_time_delivery_rate", "shipping_method", p),
        ),
    ),
)

I05 = SegmentRule(
    rule_id="I05",
    alias="category",
    noun="category",
    title="Return rate increased in some categories",
    limitations=(
        "The return rate counts only lines delivered at least the return window before the data "
        "end, so recent periods cover fewer lines.",
        "Return reasons have no approved template and are not examined.",
    ),
    hypothesis=(
        "Category return rates can differ with product mix, sellers or fulfilment within the "
        "category; this check does not establish which applies."
    ),
    recommendations=(
        "Rank sellers by return rate within the first category listed above.",
        "Break the change in NMV down by product category.",
    ),
    investigations=lambda p, cat: (
        Investigation(
            "Sellers by return rate in the category",
            IntentProposal(
                intent="ranking",
                kpi="return_rate",
                breakdown="seller",
                top_category=cat,
                period=cur_period(p),
                order="top",
            ),
        ),
        Investigation("NMV change by product category", explain("nmv", "top_category", p)),
    ),
)


def detect_i04(ctx: Ctx) -> Detection:
    return detect_segments(ctx, I04)


def detect_i05(ctx: Ctx) -> Detection:
    return detect_segments(ctx, I05)


def requests_i04(pair: PeriodPair, cfg: InsightConfig) -> list[tuple[str, IntentProposal]]:
    return [("carrier", explain("on_time_delivery_rate", "carrier", pair))]


def requests_i05(pair: PeriodPair, cfg: InsightConfig) -> list[tuple[str, IntentProposal]]:
    return [("category", explain("return_rate", "top_category", pair))]


# ---------------------------------------------------------------------------- I06
@exact
def detect_i06(ctx: Ctx) -> Detection:
    rt, c6 = ctx.cfg.materiality.rate, ctx.cfg.rules.I06
    cur_r, prev_r = ctx.result("reason.main"), ctx.result("reason.previous")
    pops = tuple(to_decimal(r.records()[0].get("denominator")) for r in (cur_r, prev_r))
    d = explain_change(cur_r, prev_r, ctx.bundle)
    cmp = ops.compare(d.current_value, d.previous_value, ctx.bundle, record=False)
    material = rate_material(cmp, rt, (pops[0], pops[1]))
    m = {"change_pp": num(cmp.absolute.value, 100), "change_pct": num(cmp.relative.value, 100)}
    if not material:
        return NotFired("the cancellation-rate change is below materiality", m)
    best = max(
        (s for s in d.segments if s.share_of_change.value is not None),
        key=lambda s: (s.share_of_change.value or Decimal(0), s.subject),
        default=None,
    )
    m["largest_share_of_change_pct"] = num(best.share_of_change.value if best else None, 100)
    if best is None or (best.share_of_change.value or 0) < c6.min_share_of_change:
        return NotFired("no single reason accounts for the threshold share of the change", m)
    p = ctx.pair
    return Found(
        title="One cancellation reason accounts for most of the cancellation-rate change",
        kpis=("cancellation_rate",),
        values=(d.current_value, d.previous_value),
        statements=[
            Statement("observed", change_sentence(cmp)),
            Statement(
                "measured",
                f"{P(best.change, 'subject')} accounted for {P(best.change)} of that change "
                f"({P(best.share_of_change)}).",
            ),
            Statement(
                "hypothesis",
                "Cancellation reasons are recorded per order by the generator; a concentrated "
                "change shows where cancellations moved, not what was behind them.",
            ),
            Statement(
                "recommendation", "Review the monthly cancellation rate across both periods."
            ),
        ],
        limitations=(
            "Reasons share the denominator (all placed orders), so their contributions add up to "
            "the rate change.",
        ),
        investigations=(
            Investigation(
                "Monthly cancellation rate",
                trend("cancellation_rate", p.previous_start, p.current_end),
            ),
        ),
        thresholds=(
            ("rate.min_abs_change_pp", str(rt.min_abs_change_pp)),
            ("rate.min_relative_change", str(rt.min_relative_change)),
            ("rate.min_population", str(rt.min_population)),
            ("I06.min_share_of_change", str(c6.min_share_of_change)),
        ),
        segments=(best.change.subject_label,),
        measures=m,
    )


def requests_i06(pair: PeriodPair, cfg: InsightConfig) -> list[tuple[str, IntentProposal]]:
    return [("reason", explain("cancellation_rate", "cancellation_reason", pair))]


# ---------------------------------------------------------------------------- I07
@exact
def detect_i07(ctx: Ctx) -> Detection:
    rt = ctx.cfg.materiality.rate
    d = explain_change(ctx.result("category.main"), ctx.result("category.previous"), ctx.bundle)
    cmp = ops.compare(d.current_value, d.previous_value, ctx.bundle, record=False)
    material = rate_material(cmp, rt)
    m = {"change_pp": num(cmp.absolute.value, 100), "change_pct": num(cmp.relative.value, 100)}
    if not material:
        return NotFired("the take-rate change is below materiality", m)
    mixes = [s.mix for s in d.segments if s.mix is not None]
    rates = [s.rate for s in d.segments if s.rate is not None]
    mix_sum = sum((e.value or Decimal(0) for e in mixes), Decimal(0))
    rate_sum = sum((e.value or Decimal(0) for e in rates), Decimal(0))
    m |= {"mix_sum_pp": num(mix_sum, 100), "rate_sum_pp": num(rate_sum, 100)}
    if abs(mix_sum) < abs(rate_sum):
        return NotFired("the within-category rate component is larger than the mix component", m)
    unit = d.total_change.unit
    mix_ev = derived(ctx.bundle, d.total_change, "mix_component_sum", mix_sum, unit=unit,
        inputs=tuple(e.id for e in mixes), name="Take rate, summed mix component")  # fmt: skip
    rate_ev = derived(ctx.bundle, d.total_change, "rate_component_sum", rate_sum, unit=unit,
        inputs=tuple(e.id for e in rates), name="Take rate, summed rate component")  # fmt: skip
    p = ctx.pair
    return Found(
        title="Take rate moved mainly through category mix",
        kpis=("take_rate",),
        values=(d.current_value, d.previous_value),
        statements=[
            Statement("observed", change_sentence(cmp)),
            Statement(
                "measured",
                f"Summed over categories, the mix component was {P(mix_ev)} and the "
                f"within-category rate component was {P(rate_ev)}, of a change of "
                f"{P(d.total_change)}.",
            ),
            Statement(
                "hypothesis",
                "The category weights in NMV may have shifted; this check does not show why, "
                "and it does not show that any commission rate was changed.",
            ),
            Statement("recommendation", "Compare NMV shares across product categories."),
            Statement("recommendation", "Break the change in net revenue down by category."),
        ],
        limitations=(
            "Mix and rate components are an arithmetic (midpoint) split of the change, not causes.",
        ),
        investigations=(
            Investigation(
                "NMV shares by product category",
                IntentProposal(
                    intent="contribution", kpi="nmv", breakdown="top_category", period=cur_period(p)
                ),
            ),
            Investigation(
                "Net revenue change by product category", explain("net_revenue", "top_category", p)
            ),
        ),
        thresholds=(
            ("rate.min_abs_change_pp", str(rt.min_abs_change_pp)),
            ("rate.min_relative_change", str(rt.min_relative_change)),
        ),
        provisional=any_immature(ctx.optional("take_months.main")),
        measures=m,
    )


def requests_i07(pair: PeriodPair, cfg: InsightConfig) -> list[tuple[str, IntentProposal]]:
    return [
        ("category", explain("take_rate", "top_category", pair)),
        ("take_months", trend("take_rate", pair.current_start, pair.current_end)),
    ]


# ---------------------------------------------------------------------------- registry
@dataclass(frozen=True)
class RuleSpec:
    id: str
    title: str
    requests: Callable[[PeriodPair, InsightConfig], list[tuple[str, IntentProposal]]]
    detect: Callable[[Ctx], Detection]


RULES: dict[str, RuleSpec] = {
    r.id: r
    for r in (
        RuleSpec("I01", "GMV and NMV moved differently", requests_i01, detect_i01),
        RuleSpec("I02", "Conversion vs cart abandonment", requests_i02, detect_i02),
        RuleSpec("I03", "Seller GMV concentration", requests_i03, detect_i03),
        RuleSpec("I04", "On-time delivery by carrier", requests_i04, detect_i04),
        RuleSpec("I05", "Return rate by category", requests_i05, detect_i05),
        RuleSpec("I06", "Cancellation-reason concentration", requests_i06, detect_i06),
        RuleSpec("I07", "Take-rate category mix", requests_i07, detect_i07),
    )
}
