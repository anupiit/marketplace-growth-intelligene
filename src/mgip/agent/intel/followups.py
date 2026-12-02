"""Follow-up question generation (Phase 9D): deterministic, catalog-bound, executable.

A follow-up is an :class:`~mgip.agent.llm.schemas.IntentProposal`: the same structured object the
guided UI builds and ``Backend.ask_guided`` executes offline through the unchanged Phase 7E graph.
The generator never runs a query and never calls a language model:

1. **Candidates** come from fixed relations only: the answered plan (KPI, dimension, periods,
   filters), the verified answer evidence (the lead product category of a breakdown), the Phase 9B
   insights (their ``investigations``), Phase 9C diagnoses (their ranked dimensions and
   ``investigations``), the approved templates of the KPI (``layer.templates_for``) and a fixed map
   of related KPIs.
2. **Validation**: each candidate must resolve through the approved ``resolve()`` to a ``Plan``.
   Clarifications and refusals are dropped with the resolver's reason. Plans the Phase 7D analysis
   is known to refuse (a rate decomposed over a partial seller ranking), periods outside the data
   window, month-based templates over partial months, the current plan, plans already asked and
   repeated plans are dropped too. A last check rejects causal wording.
3. **Selection**: in priority order (insight, segment, period, related KPI), first one suggestion
   per category for variety, then the remaining slots in priority order; at most
   ``max_suggestions``. Candidates are resolved lazily, so the work is bounded by
   ``max_resolutions``.

Question text comes from fixed sentence templates filled with catalog names, approved dimension
labels and period labels read from the RESOLVED plan, so the text describes exactly what would run.
It contains no measured value.
"""

from __future__ import annotations

import hashlib
import json
import time
from collections.abc import Iterable
from dataclasses import dataclass, field
from datetime import date, timedelta
from typing import Any, Literal

from mgip.agent.analysis.evidence import EvidenceBundle, safe_text
from mgip.agent.graph.intent import Clarification, Plan, Refusal, resolve
from mgip.agent.intel.diagnose import LABELS, SESSION_DIMENSIONS, dimensions_for, is_additive
from mgip.agent.intel.model import DiagnosticReport, InsightReport, PeriodPair
from mgip.agent.llm.schemas import IntentProposal, PeriodProposal
from mgip.agent.semantic.catalog import SemanticLayer
from mgip.agent.verify import CAUSAL

Category = Literal["insight", "segment", "period", "related_kpi"]
SourceKind = Literal["answer", "insight", "diagnosis"]
RejectCode = Literal[
    "refused",  # resolve() refused: unsupported KPI, dimension, filter or parameter
    "clarification",  # resolve() needs more detail: ambiguous, never shown
    "not_decomposable",  # resolves, but the 7D analysis refuses it (rate over a partial ranking)
    "period_unavailable",  # a period outside the data window
    "partial_months",  # a month-based template over a period that is not whole months
    "duplicate_current",  # the question that was just answered
    "asked",  # already asked in this session
    "duplicate",  # the same plan as a higher-priority suggestion
    "causal_wording",  # defence in depth: suggestion text must never imply a cause
]
CATEGORY_ORDER: tuple[Category, ...] = ("insight", "segment", "period", "related_kpi")
SINGLE_PERIOD = ("kpi_value", "contribution", "ranking")
TWO_PERIODS = ("compare_periods", "explain_change")
MONTHS = ("January", "February", "March", "April", "May", "June", "July", "August", "September",
          "October", "November", "December")  # fmt: skip
PLURAL = {
    "top_category": "product categories",
    "seller": "sellers",
    "carrier": "carriers",
    "shipping_method": "shipping methods",
    "cancellation_reason": "cancellation reasons",
    "order_status": "order statuses",
    "channel": "session channels",
    "device_type": "device types",
    "landing_page_type": "landing page types",
    "visitor_type": "visitor types",
}
FULL_YEAR_MONTHS, HALF_MONTHS, QUARTER_MONTHS = 12, 6, 3
UNIT_NAMES = {1: "month", 3: "quarter", 6: "half-year"}

# Related KPIs: Phase 9 design §8.1 d (catalog concepts), plus return rate with cancellation rate
# (Phase 9D brief §5 C). Every pair is still validated through resolve() before it is shown.
_REVENUE = "they are linked revenue measures (catalog concept: GMV vs NMV vs platform net revenue)"
RELATED: dict[str, tuple[tuple[str, str], ...]] = {
    "gmv": (("nmv", _REVENUE), ("net_revenue", _REVENUE), ("take_rate", _REVENUE)),
    "nmv": (("gmv", _REVENUE), ("net_revenue", _REVENUE), ("take_rate", _REVENUE),
            ("return_rate", "NMV is net of completed refunds (catalog concept: GMV vs NMV vs "
                            "platform net revenue)")),
    "net_revenue": (("gmv", _REVENUE), ("nmv", _REVENUE), ("take_rate", _REVENUE)),
    "take_rate": (("gmv", _REVENUE), ("nmv", _REVENUE), ("net_revenue", _REVENUE)),
    "session_conversion_rate": (("cart_abandonment_rate", "both measure the same session funnel"),),
    "cart_abandonment_rate": (("session_conversion_rate", "both measure the same session funnel"),),
    "on_time_delivery_rate": (("avg_delivery_days", "both measure delivery performance"),),
    "avg_delivery_days": (("on_time_delivery_rate", "both measure delivery performance"),),
    "cancellation_rate": (("order_count", "the cancellation rate is measured over placed orders"),
                          ("return_rate", "both measure orders or items customers did not keep")),
    "order_count": (("cancellation_rate", "the cancellation rate is measured over placed orders"),),
    "return_rate": (("nmv", "NMV is net of completed refunds (catalog concept: GMV vs NMV vs "
                            "platform net revenue)"),
                    ("cancellation_rate", "both measure orders or items customers did not keep")),
}  # fmt: skip


# ---------------------------------------------------------------------------- model
@dataclass(frozen=True)
class FollowUp:
    """One suggested next question. ``proposal`` is what ``Backend.ask_guided`` executes."""

    id: str  # stable: same plan, category and source -> same id
    question: str
    category: Category
    kpi: str
    dimension: str | None  # approved dimension label, e.g. "carrier", "session channel"
    period: str  # label of the (current) period the plan covers
    comparison_period: str | None
    source_kind: SourceKind
    source_id: str | None  # insight id or diagnosis id; None for the answer itself
    plan_id: str  # reference to the validated execution plan (template ids + bound parameters)
    template_ids: tuple[str, ...]
    rationale: str  # why it is relevant; no measured value, no causal claim
    proposal: IntentProposal


@dataclass(frozen=True)
class Rejected:
    question: str  # the rendered text when a plan existed, else a short description
    category: Category
    code: RejectCode
    reason: str
    source_id: str | None = None


@dataclass(frozen=True)
class FollowUpSet:
    current_plan_id: str | None
    suggestions: tuple[FollowUp, ...]
    rejected: tuple[Rejected, ...]
    candidates: int  # candidates built
    resolve_calls: int  # resolve() calls made (lazy: stops once the slots are filled)
    elapsed_ms: float

    def to_markdown(self) -> str:
        if not self.suggestions:
            return "No follow-up question is available for this answer."
        out = ["**Suggested next questions** (each resolves to an approved query plan)", ""]
        for s in self.suggestions:
            out.append(f"- {s.question} _({s.category.replace('_', ' ')}: {s.rationale})_")
        return "\n".join(out)


@dataclass(frozen=True)
class FollowUpContext:
    """What the generator may know about the answered question (all already verified)."""

    question: str
    proposal: IntentProposal
    plan: Plan
    window: tuple[date, date] | None = None  # (first day, data end EXCLUSIVE)
    answer_bundle: EvidenceBundle | None = None


@dataclass(frozen=True)
class FollowUpConfig:
    max_suggestions: int = 3  # Phase 9 design §8.2: never more than 3
    max_resolutions: int = 16  # hard bound on resolve() calls per answer
    ranking_n: int = 10


@dataclass(frozen=True)
class _Candidate:
    category: Category
    proposal: IntentProposal
    rationale: str
    source_kind: SourceKind = "answer"
    source_id: str | None = None
    variant: Literal["default", "offsetting"] = "default"


# ---------------------------------------------------------------------------- ids and labels
def _digest(obj: Any) -> str:
    blob = json.dumps(obj, sort_keys=True, default=str)
    return hashlib.sha256(blob.encode()).hexdigest()[:12]


def plan_id(plan: Plan) -> str:
    """Stable reference of an executable plan: intent, KPI, shape and every bound call."""
    return "pl_" + _digest({
        "intent": plan.intent, "kpi": plan.kpi_id, "breakdown": plan.breakdown,
        "grain": plan.grain if plan.intent == "trend" else None,
        "order": plan.order if plan.intent == "ranking" else None,
        "n": plan.n if plan.intent == "ranking" else None,
        "calls": [[c.role, c.template_id, sorted(c.params.items())] for c in plan.calls],
    })  # fmt: skip


def diagnosis_id(d: DiagnosticReport) -> str:
    return "dg_" + _digest({"kpi": d.kpi, "pair": d.pair.label, "v": d.rules_version})


def _month_end(d: date) -> date:
    return date(d.year + d.month // 12, d.month % 12 + 1, 1) - timedelta(days=1)


def _months(start: date, end: date) -> int | None:
    """Whole calendar months covered, or None if the period is not whole months."""
    if start.day != 1 or end != _month_end(end):
        return None
    return (end.year - start.year) * 12 + end.month - start.month + 1


def period_label(start: date, end: date) -> str:  # noqa: PLR0911 (one per shape)
    n = _months(start, end)
    if n == FULL_YEAR_MONTHS and start.month == 1:
        return str(start.year)
    if n == HALF_MONTHS and start.month in (1, 7):
        return f"H{1 if start.month == 1 else 2} {start.year}"
    if n == QUARTER_MONTHS and start.month in (1, 4, 7, 10):
        return f"{start.year}-Q{(start.month - 1) // 3 + 1}"
    if n == 1:
        return f"{MONTHS[start.month - 1]} {start.year}"
    if n is not None:
        if start.month == 1 and end.month == 12:  # noqa: PLR2004
            return f"{start.year} to {end.year}"
        return f"{MONTHS[start.month - 1]} {start.year} to {MONTHS[end.month - 1]} {end.year}"
    return f"{start.isoformat()} to {end.isoformat()}"


def _when(params: dict[str, Any]) -> str:
    """The period a call covers, read from its bound parameters (what would actually run)."""
    d = date.fromisoformat
    if "period_start" in params:
        return period_label(d(params["period_start"]), d(params["period_end"]))
    if "month_from" in params:
        return period_label(d(params["month_from"]), _month_end(d(params["month_to"])))
    if "cohort_from" in params:
        return (f"the {period_label(d(params['cohort_from']), _month_end(d(params['cohort_to'])))}"
                " acquisition cohorts")  # fmt: skip
    if "snapshot_date" in params:
        return f"the {params['snapshot_date']} snapshot"
    if "snapshot_from" in params:
        return f"the snapshots from {params['snapshot_from']} to {params['snapshot_to']}"
    return "the full history"


def _at(label: str) -> str:
    return f"at {label}" if label.endswith(" snapshot") else f"in {label}"


def _subject(p: IntentProposal) -> str:
    out = ""
    if p.top_category:
        out += f" in the {safe_text(p.top_category, 40).replace('_', ' ')} category"
    if p.seller_id is not None:
        out += f" for seller {p.seller_id}"
    if p.dimension_value and p.session_dimension:
        out += f" for {LABELS[p.session_dimension]} {safe_text(p.dimension_value, 40)}"
    if p.months_since_first_order is not None:
        out += f" at month {p.months_since_first_order} after the first order"
    return out


def _dimension(p: IntentProposal, plan: Plan) -> str | None:
    if plan.breakdown == "session_dimension" or (
        plan.breakdown == "session_dimension_month" and p.session_dimension
    ):
        return LABELS.get(p.session_dimension or "", "session dimension")
    if plan.breakdown in (None, "total", "month", "cohort", "snapshot"):
        return None
    return LABELS.get(plan.breakdown, plan.breakdown)


def render_question(  # noqa: PLR0911 (one sentence template per intent)
    plan: Plan, p: IntentProposal, layer: SemanticLayer, variant: str = "default"
) -> str:
    """Fixed sentence templates over catalog names and the resolved plan's periods."""
    name = layer.definition(plan.kpi_id).name
    calls = {c.role: c.params for c in plan.calls}
    main = _when(calls.get("main", {}))
    prev = _when(calls["previous"]) if "previous" in calls else None
    key: str = (p.session_dimension if plan.breakdown == "session_dimension" else None) or (
        plan.breakdown or ""
    )
    plural = PLURAL.get(key, key.replace("_", " "))
    subj = _subject(p)
    if plan.intent == "kpi_value":
        return f"What was {name}{subj} {_at(main)}?"
    if plan.intent == "compare_periods":
        return f"How did {name}{subj} {_at(main)} compare with {prev}?"
    if plan.intent == "explain_change":
        if variant == "offsetting":
            return (f"Which {plural} moved against the overall change in {name} between {prev} "
                    f"and {main}?")  # fmt: skip
        return f"Which {plural} accounted for the change in {name}{subj} between {prev} and {main}?"
    if plan.intent == "trend":
        by = f" by {LABELS[p.session_dimension]}" if p.session_dimension else ""
        grain = "quarterly" if plan.grain == "quarter" else "monthly"
        span = f"in {main}"
        if main == "the full history":
            span = "across the full history"
        elif " to " in main:
            span = f"from {main}" if not main.startswith("the ") else f"over {main}"
        if plan.breakdown == "cohort":
            return f"How did {name}{_subject(p)} vary by monthly acquisition cohort {span}?"
        return f"What was the {grain} trend of {name}{by}{_subject(p)} {span}?"
    if plan.intent == "ranking":
        word = "lowest" if plan.order == "bottom" else "highest"
        return f"Which {plural} had the {word} {name}{subj} {_at(main)}?"
    if plan.intent == "contribution":
        single = LABELS.get(key, key.replace("_", " "))
        return f"What share of {name} in {main} came from each {single}?"
    return f"How is {name} defined?"


# ---------------------------------------------------------------------------- periods
def _pp(start: date, end: date) -> PeriodProposal:
    return PeriodProposal(start=start.isoformat(), end=end.isoformat())


def _dates(p: PeriodProposal | None) -> tuple[date, date] | None:
    if p is None:
        return None
    try:
        return date.fromisoformat(p.start), date.fromisoformat(p.end)
    except ValueError:
        return None


def _minus_year(d: date) -> date:
    try:
        return d.replace(year=d.year - 1)
    except ValueError:  # 29 February
        return d.replace(year=d.year - 1, day=28)


def _year_earlier(period: tuple[date, date]) -> tuple[date, date]:
    start, end = period
    if _months(start, end) is not None:  # keep whole months whole (29 February)
        return start.replace(year=start.year - 1), _month_end(_minus_year(end).replace(day=1))
    return _minus_year(start), _minus_year(end)


def _preceding(period: tuple[date, date]) -> tuple[date, date] | None:
    """The calendar month, quarter or half-year immediately before (None for other periods)."""
    start, end = period
    n = _months(start, end)
    if n not in UNIT_NAMES or period_label(start, end).count(" to "):
        return None
    m = start.year * 12 + start.month - 1 - n
    first = date(m // 12, m % 12 + 1, 1)
    return first, start - timedelta(days=1)


def _full_years(span: tuple[date, date]) -> list[int]:
    start, end = span
    return [y for y in range(start.year, end.year + 1)
            if date(y, 1, 1) >= start and date(y, 12, 31) <= end]  # fmt: skip


# ---------------------------------------------------------------------------- generator
@dataclass
class FollowUpGenerator:
    layer: SemanticLayer
    config: FollowUpConfig = field(default_factory=FollowUpConfig)

    def generate(
        self,
        ctx: FollowUpContext,
        report: InsightReport | None = None,
        diagnoses: Iterable[DiagnosticReport] = (),
        asked: Iterable[str] = (),
    ) -> FollowUpSet:
        started = time.perf_counter()
        current = plan_id(ctx.plan)
        candidates = self.candidates(ctx, report, tuple(diagnoses))
        by_cat: dict[Category, list[_Candidate]] = {c: [] for c in CATEGORY_ORDER}
        for c in candidates:
            by_cat[c.category].append(c)
        state = _Selection(blocked={current} | set(asked), current=current,
                           question=_norm(ctx.question))  # fmt: skip
        cursor = dict.fromkeys(CATEGORY_ORDER, 0)
        for rnd in (1, 2):  # round 1: one per category; round 2: fill in priority order
            for cat in CATEGORY_ORDER:
                quota = 1 if rnd == 1 else self.config.max_suggestions
                taken = 0
                while (
                    taken < quota
                    and cursor[cat] < len(by_cat[cat])
                    and len(state.accepted) < self.config.max_suggestions
                    and state.resolve_calls < self.config.max_resolutions
                ):
                    cand = by_cat[cat][cursor[cat]]
                    cursor[cat] += 1
                    taken += self._consider(cand, ctx, state)
        rank = {c: i for i, c in enumerate(CATEGORY_ORDER)}
        ordered = sorted(state.accepted, key=lambda x: (rank[x[1].category], x[0]))
        return FollowUpSet(
            current_plan_id=current,
            suggestions=tuple(f for _, f in ordered),
            rejected=tuple(state.rejected),
            candidates=len(candidates),
            resolve_calls=state.resolve_calls,
            elapsed_ms=(time.perf_counter() - started) * 1000,
        )

    # ------------------------------------------------------------------ validation
    def _consider(  # noqa: PLR0911 (one return per rejection reason)
        self, cand: _Candidate, ctx: FollowUpContext, s: _Selection
    ) -> int:
        s.resolve_calls += 1
        r = resolve(cand.proposal, self.layer)
        what = f"{cand.proposal.intent} {cand.proposal.kpi or ''} {cand.proposal.breakdown or ''}"

        def reject(code: RejectCode, reason: str, text: str = what.strip()) -> int:
            s.rejected.append(Rejected(text, cand.category, code, reason, cand.source_id))
            return 0

        if isinstance(r, Refusal):
            return reject("refused", r.reason)
        if isinstance(r, Clarification):
            return reject("clarification", r.message)
        text = render_question(r, cand.proposal, self.layer, cand.variant)
        if r.intent == "explain_change" and r.breakdown == "seller" and not is_additive(r.kpi_id):
            return reject("not_decomposable", "a rate cannot be decomposed exactly over a partial "
                                              "seller ranking (Phase 7D)", text)  # fmt: skip
        periods = [x for x in (_dates(cand.proposal.period),
                               _dates(cand.proposal.comparison_period)) if x]  # fmt: skip
        if ctx.window is not None:
            first, end = ctx.window
            snap = any(
                "snapshot_date" in c.params or "snapshot_from" in c.params for c in r.calls
            )  # a snapshot may be dated on the data end itself
            if any(a < first or (b > end if snap else b >= end) for a, b in periods):
                return reject("period_unavailable", "a period lies outside the data window", text)
        monthly = any("month_from" in c.params for c in r.calls)
        if monthly and r.intent != "trend" and any(_months(a, b) is None for a, b in periods):
            return reject("partial_months", "the template is monthly and the period is not whole "
                                            "months", text)  # fmt: skip
        pid = plan_id(r)
        if pid == s.current or _norm(text) == s.question:
            return reject("duplicate_current", "the question that was just answered", text)
        if pid in s.blocked:
            return reject("asked", "already asked in this session", text)
        if pid in s.plan_ids:
            return reject("duplicate", "the same plan as a higher-priority suggestion", text)
        if CAUSAL.search(text) or CAUSAL.search(cand.rationale):
            return reject("causal_wording", "suggestion text must not imply a cause", text)
        main = next((c.params for c in r.calls if c.role == "main"), {})  # {} for a definition
        prev = next((c.params for c in r.calls if c.role == "previous"), None)
        fid = "fu_" + _digest({"plan": pid, "category": cand.category, "source": cand.source_id})
        s.plan_ids.add(pid)
        s.accepted.append((len(s.accepted), FollowUp(
            id=fid, question=text, category=cand.category, kpi=r.kpi_id,
            dimension=_dimension(cand.proposal, r), period=_when(main),
            comparison_period=_when(prev) if prev is not None else None,
            source_kind=cand.source_kind, source_id=cand.source_id, plan_id=pid,
            template_ids=tuple(dict.fromkeys(c.template_id for c in r.calls)),
            rationale=cand.rationale, proposal=cand.proposal,
        )))  # fmt: skip
        return 1

    # ------------------------------------------------------------------ candidates
    def candidates(
        self,
        ctx: FollowUpContext,
        report: InsightReport | None,
        diagnoses: tuple[DiagnosticReport, ...],
    ) -> list[_Candidate]:
        out: list[_Candidate] = []
        diags = list(diagnoses)
        for ins in report.insights if report is not None else []:
            out += [_Candidate("insight", inv.proposal, f"Follows up the insight “{ins.title}”.",
                               "insight", ins.id) for inv in ins.investigations]  # fmt: skip
            if ins.diagnosis is not None:
                diags.append(ins.diagnosis)
        for d in diags:
            out += self._from_diagnosis(d)
        out += self._segments(ctx, diags)
        out += self._periods(ctx)
        out += self._related(ctx)
        return out

    def _from_diagnosis(self, d: DiagnosticReport) -> list[_Candidate]:
        did, name = diagnosis_id(d), self.layer.definition(d.kpi).name
        out: list[_Candidate] = []
        for i, dim in enumerate(d.decomposed):
            sd = _session_key(dim.breakdown, dim.label)
            prop = _explain(d.kpi, dim.breakdown, d.pair, sd)
            if dim.offsetting:
                why = (f"The contribution analysis of {name} measured {dim.label} segments moving "
                       "in both directions.")  # fmt: skip
                out.append(_Candidate("insight", prop, why, "diagnosis", did, "offsetting"))
            else:
                lead = "the most concentrated movement" if i == 0 else "a movement"
                why = f"The contribution analysis of {name} measured {lead} by {dim.label}."
                out.append(_Candidate("insight", prop, why, "diagnosis", did))
        why = f"Suggested by the contribution analysis of {name}."
        out += [_Candidate("insight", inv.proposal, why, "diagnosis", did)
                for inv in d.investigations]  # fmt: skip
        return out

    def _segments(self, ctx: FollowUpContext, diags: list[DiagnosticReport]) -> list[_Candidate]:
        p, plan = ctx.proposal, ctx.plan
        kpi = plan.kpi_id
        name = self.layer.definition(kpi).name
        cur, prev = _dates(p.period), _dates(p.comparison_period)
        additive = is_additive(kpi)
        out: list[_Candidate] = []
        lead = self._lead_category(ctx)
        if lead is not None and cur is not None:
            cat, how = lead
            order = "top" if additive or self._lower_is_better(kpi) else "bottom"
            prop = IntentProposal(
                intent="ranking", kpi=kpi, breakdown="seller", top_category=cat,
                period=_pp(*cur), order=order, n=self.config.ranking_n,
            )  # fmt: skip
            out.append(_Candidate("segment", prop, f"Drills into {cat.replace('_', ' ')}, {how}."))
        if cur is None or plan.intent == "kpi_definition":
            return out
        current = (plan.breakdown, p.session_dimension)
        dims = [d for d in dimensions_for(kpi, self.layer)
                if (d.breakdown, d.session_dimension) != current]  # fmt: skip
        if plan.intent in TWO_PERIODS and prev is not None:
            pair = _pair(cur, prev)
            if pair is None:
                return out
            ranked = next((d.ranking for d in diags if d.kpi == kpi and d.pair == pair), [])
            order_of = {label: i for i, label in enumerate(ranked)}
            dims.sort(key=lambda d: order_of.get(d.label, len(order_of)))
            for d in dims:
                if d.skip is not None:  # known to be refused by the 7D decomposition
                    continue
                why = f"Breaks the change down by {d.label}, an approved dimension for {name}."
                if d.label in order_of:
                    why = (f"The contribution analysis decomposed {name} by {d.label}; this "
                           "question shows that breakdown.")  # fmt: skip
                out.append(_Candidate("segment", _explain(kpi, d.breakdown, pair,
                                                          d.session_dimension), why))  # fmt: skip
            return out
        for d in dims:  # one period: shares (additive) or a ranking, least favourable first
            if additive:
                prop = IntentProposal(
                    intent="contribution", kpi=kpi, breakdown=d.breakdown,
                    session_dimension=d.session_dimension, period=_pp(*cur),
                )  # fmt: skip
                why = f"Shows how {name} is distributed by {d.label}."
            else:
                order = "top" if self._lower_is_better(kpi) else "bottom"
                prop = IntentProposal(
                    intent="ranking", kpi=kpi, breakdown=d.breakdown,
                    session_dimension=d.session_dimension, period=_pp(*cur),
                    order=order, n=self.config.ranking_n,
                )  # fmt: skip
                why = f"Ranks each {d.label} by {name}, least favourable first."
            out.append(_Candidate("segment", prop, why))
        return out

    def _periods(self, ctx: FollowUpContext) -> list[_Candidate]:  # noqa: PLR0912 (per shape)
        p, plan = ctx.proposal, ctx.plan
        kpi = plan.kpi_id
        cur, prev = _dates(p.period), _dates(p.comparison_period)
        names = ("top_category", "seller_id", "session_dimension", "dimension_value",
                 "months_since_first_order")  # fmt: skip
        keep = {k: getattr(p, k) for k in names if getattr(p, k) is not None}
        if keep.get("session_dimension") and not keep.get("dimension_value"):
            keep.pop("session_dimension")  # a whole dimension is not a single value to compare
        out: list[_Candidate] = []
        snapshot = self._snapshot_periods(ctx)
        if snapshot is not None:
            return snapshot

        def compare(a: tuple[date, date], b: tuple[date, date], why: str, **kw: Any) -> None:
            out.append(_Candidate("period", IntentProposal(
                intent="compare_periods", kpi=kpi, period=_pp(*a), comparison_period=_pp(*b), **kw
            ), why))  # fmt: skip

        if plan.intent in SINGLE_PERIOD and cur is not None:
            filters = keep if plan.intent == "kpi_value" else {}
            compare(cur, _year_earlier(cur), "Compares with the same period one year earlier.",
                    **filters)  # fmt: skip
            before = _preceding(cur)
            if before is not None:
                unit = UNIT_NAMES[_months(*cur) or 0]
                compare(cur, before, f"Compares with the immediately preceding {unit}.", **filters)
        elif plan.intent in TWO_PERIODS and cur is not None and prev is not None:
            if prev[1] < cur[0]:
                sd: dict[str, Any] = {}
                if p.session_dimension and p.dimension_value:
                    sd = {"session_dimension": p.session_dimension,
                          "dimension_value": p.dimension_value}  # fmt: skip
                out.append(_Candidate("period", IntentProposal(
                    intent="trend", kpi=kpi, period=_pp(prev[0], cur[1]), **sd,
                ), "Shows the monthly path across both periods compared."))  # fmt: skip
            before = _preceding(cur)
            if before is not None and before != prev:
                unit = UNIT_NAMES[_months(*cur) or 0]
                compare(cur, before, f"Checks whether the movement also appears against the "
                                     f"immediately preceding {unit}.")  # fmt: skip
        elif plan.intent == "trend":
            span = cur
            if span is None and ctx.window is not None:
                span = (ctx.window[0], ctx.window[1] - timedelta(days=1))
            years = _full_years(span) if span is not None else []
            if years:  # the last full year of the trend against the year before it
                y = years[-1]
                why = ("Compares the last two full years of the trend." if len(years) > 1
                       else "Compares the year of the trend with the year before.")  # fmt: skip
                compare((date(y, 1, 1), date(y, 12, 31)), (date(y - 1, 1, 1), date(y - 1, 12, 31)),
                        why, **keep)  # fmt: skip
        elif plan.intent == "kpi_value" and cur is None:  # a full-history value: show its path
            out.append(_Candidate("period", IntentProposal(intent="trend", kpi=kpi, **keep),
                                  "Shows the KPI over time across the full history."))  # fmt: skip
        elif plan.intent == "kpi_definition" and ctx.window is not None:
            years = _full_years((ctx.window[0], ctx.window[1] - timedelta(days=1)))
            if years:
                y = years[-1]
                full = _pp(date(y, 1, 1), date(y, 12, 31))
                out.append(_Candidate(
                    "period", IntentProposal(intent="trend", kpi=kpi, period=full),
                    "Shows the KPI just defined over the last full year.",
                ))  # fmt: skip
                out.append(_Candidate("period", IntentProposal(
                    intent="kpi_value", kpi=kpi, period=full),
                    "Shows the value of the KPI just defined for the last full year."))  # fmt: skip
        return out

    def _snapshot_periods(self, ctx: FollowUpContext) -> list[_Candidate] | None:
        """Snapshot KPIs: the snapshot a year earlier, and the monthly snapshots before it."""
        p, plan = ctx.proposal, ctx.plan
        kpi = plan.kpi_id
        main = next((c.params for c in plan.calls if c.role == "main"), {})
        if "snapshot_date" not in main:
            return None
        snap = date.fromisoformat(str(main["snapshot_date"]))
        earlier = _minus_year(snap)
        flt = {"seller_id": p.seller_id} if plan.intent == "kpi_value" and p.seller_id else {}
        first = (date(snap.year - 1, snap.month, 1) + timedelta(days=31)).replace(day=1)
        return [
            _Candidate("period", IntentProposal(
                intent="compare_periods", kpi=kpi, period=_pp(snap, snap),
                comparison_period=_pp(earlier, earlier), **flt,
            ), "Compares with the snapshot one year earlier."),
            _Candidate("period", IntentProposal(intent="trend", kpi=kpi, period=_pp(first, snap)),
                       "Shows the marketplace-wide monthly snapshots of the preceding year."),
        ]  # fmt: skip

    def _related(self, ctx: FollowUpContext) -> list[_Candidate]:
        p, plan = ctx.proposal, ctx.plan
        name = self.layer.definition(plan.kpi_id).name
        out: list[_Candidate] = []
        for rel, reason in RELATED.get(plan.kpi_id, ()):
            why = f"Related to {name}: {reason}."
            flt = {"top_category": p.top_category} if p.top_category else {}
            if plan.intent in TWO_PERIODS and p.period and p.comparison_period:
                prop = IntentProposal(intent="compare_periods", kpi=rel, period=p.period,
                                      comparison_period=p.comparison_period, **flt)  # fmt: skip
            elif plan.intent in SINGLE_PERIOD and p.period:
                prop = IntentProposal(intent="kpi_value", kpi=rel, period=p.period,
                                      **(flt if plan.intent == "kpi_value" else {}))  # fmt: skip
            elif plan.intent == "trend":
                prop = IntentProposal(intent="trend", kpi=rel, period=p.period, grain=p.grain)
            else:
                continue
            out.append(_Candidate("related_kpi", prop, why))
        return out

    # ------------------------------------------------------------------ helpers
    def _lower_is_better(self, kpi: str) -> bool:
        return self.layer.definition(kpi).direction == "lower_is_better"

    def _lead_category(  # noqa: PLR0911 (one return per answer shape)
        self, ctx: FollowUpContext
    ) -> tuple[str, str] | None:
        """The product category to drill into, read from the VERIFIED answer (never invented)."""
        p, plan, b = ctx.proposal, ctx.plan, ctx.answer_bundle
        seller = next((t for t in self.layer.templates_for(plan.kpi_id)
                       if t.breakdown == "seller"), None)  # fmt: skip
        if seller is None or "top_category" not in seller.params:
            return None
        if plan.intent == "kpi_value" and p.top_category:
            return p.top_category, "the category asked about"
        if plan.breakdown != "top_category" or b is None:
            return None
        cited = [b.items[i] for f in b.findings for i in f.evidence_ids if i in b.items]
        cats = [e for e in cited if len(e.subject) == 1 and e.subject[0][0] == "top_category"
                and e.value is not None]  # fmt: skip
        if plan.intent == "explain_change":
            moves = [e for e in cats if e.operation.startswith("segment_change")]
            # the largest absolute movement; ties keep the answer's order; no movement, no lead
            best = max(enumerate(moves), key=lambda x: (abs(x[1].value or 0), -x[0]), default=None)
            if best is not None and best[1].value:
                why = "the product category with the largest measured movement in this answer"
                return str(best[1].subject[0][1]), why
        if plan.intent == "ranking":
            ranked = [e for e in cats if e.rank == 1]
            if ranked:
                return str(ranked[0].subject[0][1]), "the first product category in this ranking"
        if plan.intent == "contribution":
            parts = [e for e in cats if e.operation.startswith("part")]
            top = max(enumerate(parts), key=lambda x: (x[1].value or 0, -x[0]), default=None)
            if top is not None and top[1].value:
                return str(top[1].subject[0][1]), "the product category with the largest part"
        return None


@dataclass
class _Selection:
    blocked: set[str]
    current: str
    question: str
    accepted: list[tuple[int, FollowUp]] = field(default_factory=list)
    rejected: list[Rejected] = field(default_factory=list)
    plan_ids: set[str] = field(default_factory=set)
    resolve_calls: int = 0


def _norm(text: str) -> str:
    return " ".join(text.lower().strip(" ?.!").split())


def _pair(cur: tuple[date, date], prev: tuple[date, date]) -> PeriodPair | None:
    try:
        return PeriodPair(cur[0], cur[1], prev[0], prev[1])
    except ValueError:
        return None


def _session_key(breakdown: str, label: str) -> str | None:
    if breakdown != "session_dimension":
        return None
    return next((k for k in SESSION_DIMENSIONS if LABELS[k] == label), None)


def _explain(kpi: str, breakdown: str, pair: PeriodPair, session_dimension: str | None) -> Any:
    return IntentProposal(
        intent="explain_change",
        kpi=kpi,
        breakdown=breakdown,  # an approved breakdown from the catalog (validated by pydantic)
        session_dimension=session_dimension,
        period=_pp(pair.current_start, pair.current_end),
        comparison_period=_pp(pair.previous_start, pair.previous_end),
    )


def window_of(window_start: str, data_end: str) -> tuple[date, date] | None:
    """The generator's window from a DatasetWindow's strings (data end exclusive)."""
    try:
        return date.fromisoformat(window_start), date.fromisoformat(data_end)
    except ValueError:
        return None
