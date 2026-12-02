"""Unified business performance summary (Phase 9E): deterministic assembly of verified results.

One summary = a fixed plan of approved questions, answered exactly as the Phase 7E analyst answers
them, plus the Phase 9B insights, their Phase 9C diagnoses and Phase 9D follow-ups:

* every KPI line is an ``IntentProposal`` (``compare_periods``; ``kpi_value`` when no comparison
  period is available) validated by the approved ``resolve()``; its template calls go through ONE
  injected, de-duplicating :class:`~mgip.agent.intel.execution.CachedRunner` (in production the
  analyst's runner: 7C templates as ``mgip_agent`` behind the 7B validator, or ``Backend.run`` with
  its TTL cache);
* values come from the unchanged 7D operations (``kpi_value``, ``compare``, ``contribution``,
  ``rank``) in a bundle of their own, and every sentence is the verified 7D ``compose`` answer:
  the summary adds no KPI arithmetic and no wording of numbers;
* insights come from ``InsightEngine.run(..., diagnose=True)`` on the same cache, each shown in one
  section only; follow-ups come from the 9D generator, with every plan the summary already shows
  blocked, so nothing is suggested twice.

Partial failures never become values: a line that cannot be answered is ``unavailable`` with its
reason, and the section and the summary are marked ``partial``. No language model is involved.
"""

from __future__ import annotations

import time
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from datetime import date, timedelta
from decimal import Decimal
from typing import Any, Literal

from mgip.agent.analysis import ops
from mgip.agent.analysis.evidence import AnalysisError, Evidence, EvidenceBundle, Finding
from mgip.agent.compose import Answer, compose
from mgip.agent.errors import AgentError
from mgip.agent.graph.intent import Clarification, Plan, Refusal, resolve
from mgip.agent.intel.config import InsightConfig, default_insight_config
from mgip.agent.intel.engine import InsightEngine
from mgip.agent.intel.execution import CachedRunner, Runner
from mgip.agent.intel.followups import (
    FollowUp,
    FollowUpContext,
    FollowUpGenerator,
    period_label,
    plan_id,
)
from mgip.agent.intel.model import Insight, InsightReport, PeriodPair
from mgip.agent.intel.rules import Ctx, NotAssessed, amount_material, any_immature, rate_material
from mgip.agent.llm.schemas import IntentProposal, PeriodProposal
from mgip.agent.semantic.catalog import SemanticLayer
from mgip.agent.semantic.service import TemplateResult

LineStatus = Literal["compared", "current_only", "not_measurable", "unavailable"]
SectionStatus = Literal["complete", "partial", "unavailable"]
TOP_SELLERS = 10  # seller concentration: the same top-N as rule I03
EXECUTIVE_CHANGES = 5
EXECUTIVE_PER_SECTION = 2
FOLLOW_UPS_PER_SECTION = 2
PROVISIONAL_CONCEPT = "recent_period_immaturity"
RETENTION_MONTH = 1  # design section 9: month-1 retention by default
# the denominator of a verified rate that is itself a business quantity (shown, never recomputed)
POPULATION_LABELS = {"session_conversion_rate": "Sessions"}


@dataclass(frozen=True)
class SectionSpec:
    id: str
    title: str
    question: str
    kpis: tuple[str, ...]
    rules: tuple[str, ...]
    unavailable: tuple[tuple[str, str], ...] = ()  # (item, reason): needs approval, not built


_NO_TEMPLATE = (
    "no approved query template; a new template needs approval (Phase 9 design section 12)"
)
SECTIONS: tuple[SectionSpec, ...] = (
    SectionSpec("revenue", "Revenue performance", "How is marketplace revenue performing?",
                ("gmv", "nmv", "net_revenue", "aov", "take_rate"), ("I01", "I07")),
    SectionSpec("customers", "Customer growth and retention", "How are customers behaving?",
                ("repeat_purchase_rate_90d", "cohort_retention_rate", "customer_nmv_12m"), (),
                (("Unique buyers and active customers", f"{_NO_TEMPLATE} (design T1)"),
                 ("New-customer counts and customer segments", f"{_NO_TEMPLATE} (design T2, T3)"))),
    SectionSpec("sellers", "Seller performance", "How are sellers performing?",
                ("gross_margin_rate", "seller_defect_rate"), ("I03",),
                (("Seller risk tiers and ML risk probabilities", f"{_NO_TEMPLATE} (design T4, T5)"),
                 ("Active seller count", _NO_TEMPLATE))),
    SectionSpec("funnel", "Conversion funnel", "Is the conversion funnel improving?",
                ("session_conversion_rate", "cart_abandonment_rate"), ("I02",)),
    SectionSpec("operations", "Operational efficiency", "Are operations efficient?",
                ("order_count", "cancellation_rate"), ("I06",),
                (("Seller handling time", _NO_TEMPLATE),
                 ("Customer complaints", "not part of the dataset"))),
    SectionSpec("delivery", "Delivery and returns",
                "Are delivery and returns within acceptable performance levels?",
                ("on_time_delivery_rate", "avg_delivery_days", "return_rate"), ("I04", "I05"),
                (("Return reasons", f"{_NO_TEMPLATE} (design T6)"),)),
)  # fmt: skip


# ---------------------------------------------------------------------------- output model
@dataclass(frozen=True)
class KpiLine:
    kpi: str
    name: str
    status: LineStatus
    reason: str  # why a line is not a full comparison ("" when compared)
    proposal: IntentProposal | None = None
    plan: Plan | None = None
    bundle: EvidenceBundle | None = None  # this line's own evidence
    answer: Answer | None = None  # the verified 7D answer for the same question
    current_id: str | None = None
    previous_id: str | None = None
    change_id: str | None = None
    change_pct_id: str | None = None  # None when the relative change is not meaningful
    material: bool | None = None  # 9B thresholds; None = not assessable
    provisional: bool = False

    @property
    def populations(self) -> tuple[Decimal | None, Decimal | None]:
        """The denominators of the verified values (e.g. sessions for a conversion rate)."""
        cur, prev = self.ev(self.current_id), self.ev(self.previous_id)
        return (cur.denominator if cur else None, prev.denominator if prev else None)

    def ev(self, evidence_id: str | None) -> Evidence | None:
        if self.bundle is None or evidence_id is None:
            return None
        return self.bundle.items.get(evidence_id)


@dataclass(frozen=True)
class Breakdown:
    """A supporting verified view (shares, a ranking, concentration) in its own bundle."""

    title: str
    status: Literal["ok", "unavailable"]
    reason: str = ""
    bundle: EvidenceBundle | None = None
    answer: Answer | None = None
    values: tuple[tuple[str, str | None, str | None], ...] = ()  # (label, current id, prev id)
    plan_ids: tuple[str, ...] = ()


@dataclass
class Section:
    spec: SectionSpec
    lines: list[KpiLine] = field(default_factory=list)
    breakdowns: list[Breakdown] = field(default_factory=list)
    insights: list[Insight] = field(default_factory=list)
    follow_ups: list[FollowUp] = field(default_factory=list)

    @property
    def status(self) -> SectionStatus:
        if not any(x.status in ("compared", "current_only") for x in self.lines):
            return "unavailable"
        bad = [x for x in self.lines if x.status != "compared"]
        broken = [b for b in self.breakdowns if b.status != "ok"]
        return "partial" if bad or broken else "complete"


@dataclass
class BusinessSummary:
    pair: PeriodPair
    comparison_available: bool
    rules_version: int
    disclaimer: str
    sections: list[Section] = field(default_factory=list)
    insight_report: InsightReport | None = None
    insights_error: str | None = None
    executive: list[tuple[str, str]] = field(default_factory=list)  # (section id, verified text)
    limitations: list[str] = field(default_factory=list)
    # performance (not findings)
    template_calls: int = 0
    queries: int = 0
    cache_hits: int = 0
    failures: int = 0
    elapsed_ms: float = 0.0

    @property
    def status(self) -> SectionStatus:
        states = {s.status for s in self.sections}
        if states == {"complete"}:
            return "complete"
        return "unavailable" if states == {"unavailable"} else "partial"

    @property
    def current_label(self) -> str:
        return _label(self.pair.current_start, self.pair.current_end)

    @property
    def previous_label(self) -> str:
        return _label(self.pair.previous_start, self.pair.previous_end)

    def to_markdown(self) -> str:
        out = [f"# Business performance summary: {self.current_label} vs {self.previous_label}",
               "", f"_Synthetic data. {self.disclaimer}_", "",
               f"Status: **{self.status}**. Rules version {self.rules_version}. Every number is a "
               "verified 7D answer from approved query templates.", ""]  # fmt: skip
        if not self.comparison_available:
            out += ["**No comparison period:** it lies before the data window; values are shown "
                    "for the current period only.", ""]  # fmt: skip
        out += ["## Executive summary", ""]
        out += [f"- {text}" for _, text in self.executive] or ["- No material change."]
        out.append("")
        for s in self.sections:
            out += [f"## {s.spec.title} ({s.status})", "", f"_{s.spec.question}_", ""]
            for x in s.lines:
                flag = " _(provisional: refunds may still arrive)_" * x.provisional
                text = x.answer.direct_answer if x.answer else f"{x.name}: {x.reason}"
                mat = {True: " **[material]**", False: "", None: ""}[x.material]
                out.append(f"- {text}{mat}{flag}")
                if x.kpi in POPULATION_LABELS and x.status in ("compared", "current_only"):
                    out.append(f"  - {population_text(x)}")
            for b in s.breakdowns:
                body = b.answer.direct_answer if b.answer else b.reason
                out.append(f"- {b.title}: {body}")
            for item, why in s.spec.unavailable:
                out.append(f"- _{item}: not available ({why})._")
            for ins in s.insights:
                out += ["", f"**Insight:** {ins.title}"]
                if ins.diagnosis is not None:
                    out.append(
                        f"(root-cause exploration attached: {', '.join(ins.diagnosis.ranking)})"
                    )
            if s.follow_ups:
                out += ["", "Next questions:"] + [f"- {f.question}" for f in s.follow_ups]
            out.append("")
        if self.limitations:
            out += ["## Limitations", ""] + [f"- {x}" for x in self.limitations] + [""]
        out.append(f"_{self.disclaimer}_")
        return "\n".join(out)


# ---------------------------------------------------------------------------- periods
class SummaryPeriodError(ValueError):
    """The requested periods cannot be summarised as asked (never silently adjusted)."""


def _month_end(d: date) -> date:
    return date(d.year + d.month // 12, d.month % 12 + 1, 1) - timedelta(days=1)


def _whole_months(start: date, end: date) -> bool:
    return start.day == 1 and end == _month_end(end)


def _label(start: date, end: date) -> str:
    return period_label(start, end)


def summary_pair(
    start: date, end: date, comparison: Literal["year_earlier", "preceding"] = "year_earlier"
) -> PeriodPair:
    """The current period and its comparison: the same period a year earlier, or the period of
    equal length immediately before. Whole calendar months only (the session and cohort templates
    are monthly); anything else is refused, never widened."""
    if not _whole_months(start, end) or start > end:
        raise SummaryPeriodError("a summary period must be whole calendar months")
    if comparison == "year_earlier":
        prev_end = _month_end(end.replace(day=1, year=end.year - 1))
        return PeriodPair(start, end, start.replace(year=start.year - 1), prev_end)
    months = (end.year - start.year) * 12 + end.month - start.month + 1
    m = start.year * 12 + start.month - 1 - months
    first = date(m // 12, m % 12 + 1, 1)
    return PeriodPair(start, end, first, start - timedelta(days=1))


def check_pair(pair: PeriodPair, window: tuple[date, date]) -> bool:
    """Raises if the current period is not complete inside the data window. Returns whether the
    comparison period is fully inside it (if not, there is no comparison, and never a zero)."""
    first, end_exclusive = window
    if not (_whole_months(pair.current_start, pair.current_end)
            and _whole_months(pair.previous_start, pair.previous_end)):  # fmt: skip
        raise SummaryPeriodError("summary periods must be whole calendar months")
    if pair.current_end >= end_exclusive:
        raise SummaryPeriodError(
            f"the period {_label(pair.current_start, pair.current_end)} is incomplete: the data "
            f"ends before {end_exclusive.isoformat()}; choose a period that ends earlier"
        )
    if pair.current_start < first:
        raise SummaryPeriodError(f"the period starts before the data window ({first.isoformat()})")
    return pair.previous_start >= first


# ---------------------------------------------------------------------------- service
@dataclass
class SummaryService:
    layer: SemanticLayer
    config: InsightConfig = field(default_factory=default_insight_config)

    def build(
        self,
        pair: PeriodPair,
        runner: Runner,
        window: tuple[date, date],
        *,
        insights: bool = True,
        diagnose: bool = True,
        follow_ups: bool = True,
    ) -> BusinessSummary:
        started = time.perf_counter()
        comparable = check_pair(pair, window)
        run = (
            runner
            if isinstance(runner, CachedRunner)
            else CachedRunner(runner, self.layer.templates)
        )
        s = BusinessSummary(pair, comparable, self.config.version,
                            self.layer.catalog.synthetic_data_disclaimer)  # fmt: skip
        for spec in SECTIONS:
            sec = Section(spec)
            for kpi in spec.kpis:
                sec.lines.append(self._line(kpi, pair, comparable, window, run))
            sec.breakdowns += self._breakdowns(spec.id, pair, comparable, run)
            s.sections.append(sec)
        if insights and comparable:
            try:
                report = InsightEngine(self.layer, self.config).run(pair, run, diagnose=diagnose)
            except (AgentError, AnalysisError, ArithmeticError, ValueError) as exc:
                s.insights_error = type(exc).__name__
            else:
                s.insight_report = report
                owner = {r: sec for sec in s.sections for r in sec.spec.rules}
                for ins in report.insights:  # each insight in ONE section (its rule's)
                    owner[ins.rule_id].insights.append(ins)
        s.executive = self._executive(s)
        if follow_ups:
            self._follow_ups(s, window)
        s.limitations = self._limitations(s)
        s.template_calls, s.queries = run.calls, run.queries
        s.cache_hits, s.failures = run.hits, run.failures
        s.elapsed_ms = (time.perf_counter() - started) * 1000
        return s

    # ------------------------------------------------------------------ KPI lines
    def _proposal(self, kpi: str, pair: PeriodPair, comparable: bool, window: tuple[date, date]
                  ) -> IntentProposal | str:  # fmt: skip
        extra: dict[str, Any] = {}
        if kpi == "cohort_retention_rate":
            extra["months_since_first_order"] = RETENTION_MONTH
        cur = (pair.current_start, pair.current_end)
        prev = (pair.previous_start, pair.previous_end)
        if kpi == "seller_defect_rate":  # snapshot KPI: the snapshot right after each period
            # (a period ends before the data end, so that snapshot is never after the data end)
            cur = (pair.current_end + timedelta(days=1),) * 2
            prev = (pair.previous_end + timedelta(days=1),) * 2
        p = PeriodProposal(start=cur[0].isoformat(), end=cur[1].isoformat())
        if not comparable:
            return IntentProposal(intent="kpi_value", kpi=kpi, period=p, **extra)
        c = PeriodProposal(start=prev[0].isoformat(), end=prev[1].isoformat())
        return IntentProposal(intent="compare_periods", kpi=kpi, period=p, comparison_period=c,
                              **extra)  # fmt: skip

    def _execute(self, proposal: IntentProposal, run: Runner
                 ) -> tuple[Plan, dict[str, TemplateResult]] | str:  # fmt: skip
        r = resolve(proposal, self.layer)
        if isinstance(r, Refusal):
            return f"not supported: {r.reason}"
        if isinstance(r, Clarification):
            return f"needs clarification: {r.message}"
        results: dict[str, TemplateResult] = {}
        for c in r.calls:
            try:
                results[c.role] = run(c.template_id, dict(c.params))
            except AgentError as exc:  # recorded as unavailable, never as a value
                return f"query failed ({exc.code})"
        if any(res.metadata["row_count"] == 0 for res in results.values()):
            return "no data for this period (not zero: nothing to measure)"
        return r, results

    def _line(self, kpi: str, pair: PeriodPair, comparable: bool, window: tuple[date, date],
              run: Runner) -> KpiLine:  # fmt: skip
        name = self.layer.definition(kpi).name
        prop = self._proposal(kpi, pair, comparable, window)
        if isinstance(prop, str):
            return KpiLine(kpi, name, "unavailable", prop)
        got = self._execute(prop, run)
        if isinstance(got, str):
            return KpiLine(kpi, name, "unavailable", got, prop)
        plan, results = got
        b = EvidenceBundle(self.layer.catalog.synthetic_data_disclaimer)
        try:  # exactly the analyst's 7D steps for kpi_value / compare_periods
            cur = ops.kpi_value(results["main"], b)
            comp = None
            if "previous" in results:
                prev = ops.kpi_value(results["previous"], b)
                b.findings.clear()
                comp = ops.compare(cur, prev, b)
        except AnalysisError as exc:
            return KpiLine(kpi, name, "unavailable", exc.detail, prop, plan)
        answer = compose(b, "concise")
        provisional = self._provisional(kpi, pair, run)
        if comp is None:
            why = ("no comparison period (before the data window)" if cur.value is not None
                   else "not measurable (NULL, not zero)")  # fmt: skip
            status: LineStatus = "current_only" if cur.value is not None else "not_measurable"
            return KpiLine(kpi, name, status, why, prop, plan, b, answer, cur.id,
                           provisional=provisional)  # fmt: skip
        if comp.absolute.value is None:
            return KpiLine(kpi, name, "not_measurable",
                           "not measurable in both periods (for example censored cohorts: NULL, "
                           "not zero)", prop, plan, b, answer, cur.id, comp.previous.id,
                           provisional=provisional)  # fmt: skip
        prev_v = comp.previous.value
        pct = comp.relative.id if prev_v is not None and prev_v > 0 else None
        material = self._material(comp, pair, b)
        return KpiLine(kpi, name, "compared", "", prop, plan, b, answer, cur.id, comp.previous.id,
                       comp.absolute.id, pct, material, provisional)  # fmt: skip

    def _material(self, comp: ops.Comparison, pair: PeriodPair, b: EvidenceBundle) -> bool | None:
        """The 9B materiality thresholds (rules version in use); None when not assessable."""
        try:
            if comp.current.unit == "ratio":
                return rate_material(comp, self.config.materiality.rate)
            return amount_material(comp, Ctx("summary", pair, self.config, b, {}))
        except NotAssessed:
            return None

    def _provisional(self, kpi: str, pair: PeriodPair, run: Runner) -> bool:
        """Recent refunds may still arrive: the KPI's monthly template flags immature months."""
        concepts = {c.id for c in self.layer.concepts_for(kpi)}
        monthly = next((t for t in self.layer.templates_for(kpi) if t.breakdown == "month"), None)
        if PROVISIONAL_CONCEPT not in concepts or monthly is None:
            return False
        if "is_refund_mature" not in monthly.sql:
            return False
        params = {"month_from": pair.current_start.isoformat(),
                  "month_to": pair.current_end.replace(day=1).isoformat()}  # fmt: skip
        try:
            return any_immature(run(monthly.id, params))
        except AgentError:
            return True  # unknown maturity is never presented as final

    # ------------------------------------------------------------------ breakdowns
    def _breakdowns(self, section: str, pair: PeriodPair, comparable: bool, run: Runner
                    ) -> list[Breakdown]:  # fmt: skip
        cur = PeriodProposal(start=pair.current_start.isoformat(), end=pair.current_end.isoformat())
        if section == "sellers":
            return [self._concentration(pair, comparable, run)]
        if section == "operations":
            return [self._answer("Orders by status", IntentProposal(
                intent="contribution", kpi="order_count", breakdown="order_status", period=cur),
                run)]  # fmt: skip
        if section == "delivery":
            return [
                self._answer("Carriers by on-time delivery rate (lowest first)", IntentProposal(
                    intent="ranking", kpi="on_time_delivery_rate", breakdown="carrier",
                    period=cur, order="bottom", n=10), run),
                self._answer("Product categories by return rate (highest first)", IntentProposal(
                    intent="ranking", kpi="return_rate", breakdown="top_category", period=cur,
                    order="top", n=10), run),
            ]  # fmt: skip
        if section == "funnel":
            return []  # sessions are shown from the conversion line's own denominator
        return []

    def _answer(self, title: str, proposal: IntentProposal, run: Runner) -> Breakdown:
        got = self._execute(proposal, run)
        if isinstance(got, str):
            return Breakdown(title, "unavailable", got)
        plan, results = got
        b = EvidenceBundle(self.layer.catalog.synthetic_data_disclaimer)
        try:  # the analyst's 7D steps for ranking / contribution
            if plan.intent == "ranking":
                ops.rank(results["main"], b, plan.n, plan.order)
            else:
                total = self._total(b, results.get("total_current"))
                measure = None if ops.COMPONENT_UNITS[plan.kpi_id][1] is None else "numerator"
                ops.contribution(results["main"], b, measure, total)  # type: ignore[arg-type]
        except AnalysisError as exc:
            return Breakdown(title, "unavailable", exc.detail)
        return Breakdown(title, "ok", "", b, compose(b, "concise"), plan_ids=(plan_id(plan),))

    @staticmethod
    def _total(b: EvidenceBundle, result: TemplateResult | None) -> Evidence | None:
        if result is None:
            return None
        ev = ops.kpi_value(result, b)
        b.findings.pop()  # a supporting total, not a finding (as in the analyst)
        return ev

    def _concentration(self, pair: PeriodPair, comparable: bool, run: Runner) -> Breakdown:
        """GMV share of the top sellers in each period: 7D contribution over gmv.by_seller with the
        period total (the I03 inputs), compared with 7D compare. No new arithmetic."""
        title = f"GMV share of the top {TOP_SELLERS} sellers"
        b = EvidenceBundle(self.layer.catalog.synthetic_data_disclaimer)
        periods = [(pair.current_start, pair.current_end)]
        if comparable:
            periods.append((pair.previous_start, pair.previous_end))
        cums: list[Evidence] = []
        plans: list[str] = []
        for start, end in periods:
            prop = IntentProposal(intent="contribution", kpi="gmv", breakdown="seller",
                                  period=PeriodProposal(start=start.isoformat(),
                                                        end=end.isoformat()))  # fmt: skip
            got = self._execute(prop, run)
            if isinstance(got, str):
                return Breakdown(title, "unavailable", got)
            plan, results = got
            try:
                total = self._total(b, results.get("total_current"))
                parts = ops.contribution(results["main"], b, None, total)
            except AnalysisError as exc:
                return Breakdown(title, "unavailable", exc.detail)
            if len(parts) < TOP_SELLERS:
                return Breakdown(title, "unavailable", "fewer sellers than the top-N measure needs")
            cums.append(parts[TOP_SELLERS - 1].cumulative)
            plans.append(plan_id(plan))
        b.findings.clear()
        if len(cums) == 2:  # noqa: PLR2004
            ops.compare(cums[0], cums[1], b)
        else:  # no comparison period: the current value only
            b.record(Finding("value", (cums[0].id,)))
        return Breakdown(title, "ok", "", b, compose(b, "concise"),
                         ((title, cums[0].id, cums[1].id if len(cums) > 1 else None),),
                         tuple(plans))  # fmt: skip

    # ------------------------------------------------------------------ executive summary
    def _executive(self, s: BusinessSummary) -> list[tuple[str, str]]:
        """The material KPI changes, largest relative change first, then the fired insights.
        Every entry is verified text (a 7D answer or an insight title)."""
        material = [(sec.spec.id, x) for sec in s.sections for x in sec.lines
                    if x.material and x.answer is not None]  # fmt: skip

        def size(item: tuple[str, KpiLine]) -> tuple[Decimal, str]:
            ev = item[1].ev(item[1].change_pct_id)
            return (-(abs(ev.value) if ev is not None and ev.value is not None else Decimal(0)),
                    item[1].kpi)  # fmt: skip

        out: list[tuple[str, str]] = []
        per: dict[str, int] = {}
        for sid, x in sorted(material, key=size):  # breadth: at most 2 per section
            if x.answer is None or per.get(sid, 0) >= EXECUTIVE_PER_SECTION:
                continue
            per[sid] = per.get(sid, 0) + 1
            out.append((sid, x.answer.direct_answer))
        out = out[:EXECUTIVE_CHANGES]
        for sec in s.sections:
            for ins in sec.insights:
                flag = " (provisional)" * ins.provisional
                out.append((sec.spec.id, f"Insight: {ins.title}{flag}."))
        return out

    # ------------------------------------------------------------------ follow-ups
    def _follow_ups(self, s: BusinessSummary, window: tuple[date, date]) -> None:
        gen = FollowUpGenerator(self.layer)
        shown = {plan_id(x.plan) for sec in s.sections for x in sec.lines if x.plan}
        shown |= {p for sec in s.sections for b in sec.breakdowns for p in b.plan_ids}
        used: set[str] = set()
        for sec in s.sections:
            lead = self._lead(sec)
            if lead is None or lead.plan is None or lead.proposal is None:
                continue
            report = None
            if s.insight_report is not None:
                report = InsightReport(s.pair, s.rules_version, s.insight_report.bundle,
                                       [o for o in s.insight_report.outcomes
                                        if o.rule_id in sec.spec.rules],
                                       s.insight_report.priority)  # fmt: skip
            ctx = FollowUpContext(f"summary:{sec.spec.id}", lead.proposal, lead.plan, window,
                                  lead.bundle)  # fmt: skip
            fs = gen.generate(ctx, report, asked=shown | used)
            picked = [f for f in fs.suggestions if f.plan_id not in used][:FOLLOW_UPS_PER_SECTION]
            used |= {f.plan_id for f in picked}
            sec.follow_ups = picked

    @staticmethod
    def _lead(sec: Section) -> KpiLine | None:
        """The section's most material compared line, else its first compared line."""
        compared = [x for x in sec.lines if x.status == "compared"]
        material = [x for x in compared if x.material]
        pool = material or compared
        if not pool:
            return None

        def size(x: KpiLine) -> Decimal:
            ev = x.ev(x.change_pct_id)
            return -(abs(ev.value) if ev is not None and ev.value is not None else Decimal(0))

        return sorted(pool, key=size)[0] if material else pool[0]

    # ------------------------------------------------------------------ limitations
    def _limitations(self, s: BusinessSummary) -> list[str]:
        out = []
        for sec in s.sections:
            for x in sec.lines:
                if x.status != "compared":
                    out.append(f"{sec.spec.title}: {x.name} {x.status.replace('_', ' ')} "
                               f"({x.reason}).")  # fmt: skip
            for b in sec.breakdowns:
                if b.status != "ok":
                    out.append(f"{sec.spec.title}: {b.title} unavailable ({b.reason}).")
        if any(x.provisional for sec in s.sections for x in sec.lines):
            out.append("Provisional values: refunds can arrive up to 30 days after delivery, so "
                       "the latest months can still fall (catalog concept: recent periods are "
                       "not final).")  # fmt: skip
        if s.insights_error:
            out.append(f"Insights could not be evaluated ({s.insights_error}); the KPI values "
                       "stand without them.")  # fmt: skip
        elif not s.comparison_available:
            out.append("Insights need two periods and were not evaluated.")
        out.append(
            "Materiality uses the business thresholds of the insight rules (version "
            f"{s.rules_version}); it is not a statistical significance test."
        )
        out.append(
            "Customer KPIs are cohort-based: the period selects acquisition cohorts, and "
            "recent cohorts are censored (no value, not zero)."
        )
        return out


def evidence_rows(
    bundle: EvidenceBundle | None, ids: Iterable[str | None]
) -> list[Mapping[str, Any]]:
    """Evidence table rows for the given ids (for display)."""
    if bundle is None:
        return []
    return [bundle.items[i].as_row() for i in ids if i is not None and i in bundle.items]


def population_text(line: KpiLine) -> str:
    """E.g. "Sessions (the denominator of the verified rate): 1,234 in 2025; 987 in 2024"."""
    cur, prev = line.populations
    parts = []
    for value, ev_id in ((cur, line.current_id), (prev, line.previous_id)):
        ev = line.ev(ev_id)
        if value is not None and ev is not None and ev.period is not None:
            parts.append(f"{value:,.0f} ({ev.period.label})")
    label = POPULATION_LABELS.get(line.kpi, "Population")
    return f"{label} (the denominator of the verified rate): " + "; ".join(
        parts or ["not available"]
    )
