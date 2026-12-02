"""Phase 9C: root-cause exploration — WHERE a KPI changed between two periods, never WHY.

Documentation: docs/AI_ANALYST.md ("KPI change diagnosis").

For one KPI and a period pair:

1. Headline: ``compare_periods`` of the KPI total, resolved by ``graph.intent.resolve`` and run
   through the injected runner; ``ops.compare`` gives the change. A change below the 9B materiality
   thresholds stops here (no breakdown queries), unless the caller already established materiality
   (an insight).
2. Dimensions: the KPI's approved breakdowns from the semantic catalog (``templates_for``), minus
   time breakdowns; session dimensions are expanded one at a time; a seller breakdown of a rate is
   skipped up front (the analysis layer cannot decompose a rate over a partial seller list).
   Bounded by ``diagnostics.max_dimensions`` and ``max_template_calls``.
3. Per dimension: an ``explain_change`` proposal → ``resolve`` → approved template calls → the
   existing ``decomposition.explain_change`` (additive, or rate/mix with own-rate and volume-mix
   components). Nothing here computes a KPI.
4. Positive and negative contributions are separated and ranked; their sums, the residual ("all
   other sellers") and the share of absolute movement in the listed segments are recorded as
   evidence. Undefined shares stay undefined; missing data is never turned into zero.
5. Every statement is verified with the unchanged 7D verifier against the diagnosis' OWN bundle.

No language model, no SQL, no database connection in this module.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from datetime import date
from decimal import Decimal
from typing import Any

from mgip.agent.analysis import ops
from mgip.agent.analysis.decomposition import Decomposition, SegmentChange, explain_change
from mgip.agent.analysis.evidence import (
    AnalysisError,
    Evidence,
    EvidenceBundle,
    exact,
    to_decimal,
)
from mgip.agent.analysis.ops import Comparison, ResultView
from mgip.agent.compose import EXACT
from mgip.agent.errors import AgentError
from mgip.agent.graph.intent import Clarification, Plan, Refusal, resolve
from mgip.agent.intel.config import InsightConfig, default_insight_config
from mgip.agent.intel.execution import CachedRunner, Runner, cached
from mgip.agent.intel.model import (
    Contributor,
    DiagnosticReport,
    DimensionResult,
    Investigation,
    PeriodPair,
    Statement,
)
from mgip.agent.intel.rules import (
    Ctx,
    NotAssessed,
    P,
    amount_material,
    change_sentence,
    compare,
    cur_period,
    derived,
    explain,
    rate_material,
    trend,
)
from mgip.agent.llm.schemas import IntentProposal
from mgip.agent.semantic.catalog import SemanticLayer
from mgip.agent.semantic.service import TemplateResult
from mgip.agent.verify import Draft, Verification, verify

# The 12 KPIs with a non-temporal approved breakdown (design §7.2)
SUPPORTED_KPIS = (
    "gmv", "nmv", "net_revenue", "take_rate", "gross_margin_rate", "return_rate",
    "on_time_delivery_rate", "avg_delivery_days", "cancellation_rate", "order_count",
    "session_conversion_rate", "cart_abandonment_rate",
)  # fmt: skip
UNSUPPORTED_REASONS = {
    "aov": "AOV is an order-level mean with no approved breakdown template; order-level KPIs are "
    "not split by seller or category.",
    "repeat_purchase_rate_90d": "Only acquisition-cohort breakdowns are approved, and a change is "
    "explained by a dimension, not by time periods.",
    "cohort_retention_rate": "Only acquisition-cohort breakdowns are approved, and a change is "
    "explained by a dimension, not by time periods.",
    "customer_nmv_12m": "Only acquisition-cohort breakdowns are approved, and a change is "
    "explained by a dimension, not by time periods.",
    "seller_defect_rate": "The only breakdown is a partial seller ranking of a rate measured at "
    "monthly snapshots, which cannot be decomposed exactly.",
}
TIME_BREAKDOWNS = frozenset(
    {"total", "month", "cohort", "snapshot", "session_dimension_month", "months_since_first_order"}
)
SESSION_DIMENSIONS = ("channel", "device_type", "landing_page_type", "visitor_type")
LABELS = {
    "top_category": "product category",  # never "top-level": a superlative for the verifier
    "seller": "seller",
    "carrier": "carrier",
    "shipping_method": "shipping method",
    "cancellation_reason": "cancellation reason",
    "order_status": "order status",
    "channel": "session channel",
    "device_type": "device type",
    "landing_page_type": "landing page type",
    "visitor_type": "visitor type",
}
MONTH_PARAMS = ("month_from", "cohort_from", "snapshot_from")


@dataclass(frozen=True)
class DimensionPlan:
    breakdown: str
    session_dimension: str | None = None
    skip: str | None = None  # a reason known before any query

    @property
    def label(self) -> str:
        return LABELS.get(self.session_dimension or self.breakdown, self.breakdown)


def is_additive(kpi: str) -> bool:
    return ops.COMPONENT_UNITS[kpi][1] is None


def dimensions_for(kpi: str, layer: SemanticLayer) -> list[DimensionPlan]:
    """The KPI's approved, non-time breakdowns in catalog order (session dimensions expanded)."""
    seen: list[str] = []
    for t in layer.templates_for(kpi):
        if t.breakdown not in TIME_BREAKDOWNS and t.breakdown not in seen:
            seen.append(t.breakdown)
    out: list[DimensionPlan] = []
    for b in seen:
        if b == "session_dimension":
            out += [DimensionPlan(b, d) for d in SESSION_DIMENSIONS]
        elif b == "seller" and not is_additive(kpi):
            out.append(DimensionPlan(b, skip="a rate cannot be decomposed exactly over a partial "
                                              "seller ranking"))  # fmt: skip
        else:
            out.append(DimensionPlan(b))
    return out


def _whole_months(pair: PeriodPair) -> bool:
    def ok(start: date, end: date) -> bool:
        nxt = date(end.year + (end.month == 12), end.month % 12 + 1, 1)  # noqa: PLR2004
        return start.day == 1 and (nxt - end).days == 1

    return ok(pair.current_start, pair.current_end) and ok(pair.previous_start, pair.previous_end)


@dataclass
class Diagnoser:
    layer: SemanticLayer
    config: InsightConfig = field(default_factory=default_insight_config)

    # ------------------------------------------------------------------ public
    def diagnose(
        self, kpi: str, pair: PeriodPair, runner: Runner, *, require_material: bool = True
    ) -> DiagnosticReport:
        started = time.perf_counter()
        run = cached(runner, self.layer.templates)
        before = (run.calls, run.queries, run.hits)
        report = self._diagnose(kpi, pair, run, require_material)
        report.template_calls = run.calls - before[0]
        report.queries = run.queries - before[1]
        report.cache_hits = run.hits - before[2]
        report.elapsed_ms = int((time.perf_counter() - started) * 1000)
        return report

    # ------------------------------------------------------------------ steps
    def _new(self, kpi: str, pair: PeriodPair, status: Any, reason: str) -> DiagnosticReport:
        bundle = EvidenceBundle(self.layer.catalog.synthetic_data_disclaimer)
        return DiagnosticReport(kpi, pair, status, reason, bundle, self.config.version)

    def _diagnose(
        self, kpi: str, pair: PeriodPair, run: CachedRunner, require_material: bool
    ) -> DiagnosticReport:
        if kpi not in SUPPORTED_KPIS:
            why = UNSUPPORTED_REASONS.get(kpi, "not an approved KPI with a breakdown dimension")
            return self._new(kpi, pair, "unsupported", why)
        report = self._new(kpi, pair, "diagnosed", "")
        b = report.bundle
        try:
            head = self._headline(kpi, pair, run, b)
        except (NotAssessed, AnalysisError, AgentError) as exc:
            report.status = "not_assessed"
            report.reason = str(getattr(exc, "reason", None) or getattr(exc, "detail", exc))
            return report
        report.headline_ids = (head.previous.id, head.current.id, head.absolute.id,
                               head.relative.id)  # fmt: skip
        try:
            report.material = self._material(head, pair, b)
        except NotAssessed as exc:
            if require_material:
                report.status, report.reason = "not_assessed", exc.reason
                return report
            report.material = None  # materiality established by the caller (an insight)
        if require_material and report.material is False:
            report.status = "no_material_change"
            report.reason = "the change is below the materiality thresholds; no breakdown was run"
            report.statements = (Statement("observed", change_sentence(head)),)
            report.verification = self._verify(report.statements, b)
            return report
        budget = self.config.diagnostics.max_template_calls - 2  # the headline used two calls
        examined = 0
        for dp in dimensions_for(kpi, self.layer):
            if dp.skip is not None:
                report.dimensions.append(DimensionResult(dp.label, dp.breakdown, "not_decomposable",
                                                         dp.skip))  # fmt: skip
                continue
            if examined >= self.config.diagnostics.max_dimensions:
                report.dimensions.append(DimensionResult(dp.label, dp.breakdown, "not_examined",
                                                         "dimension budget reached"))  # fmt: skip
                continue
            res = self._dimension(kpi, pair, dp, run, head, b, budget)
            budget -= res.calls
            examined += res.status != "not_examined"
            report.dimensions.append(res)
        if not report.decomposed:
            report.status = "not_assessed"
            report.reason = "no approved dimension could be decomposed for this change"
        report.statements, report.investigations = self._summary(kpi, pair, head, report)
        report.verification = self._verify(report.statements, b)
        report.limitations = (
            "Contributions are arithmetic: they show where the change occurred, not what "
            "caused it.",
            "Dimensions are examined one at a time; joint effects across dimensions are not "
            "separated.",
        )
        return report

    def _execute(
        self, proposal: IntentProposal, run: CachedRunner
    ) -> tuple[Plan, dict[str, TemplateResult]] | str:
        plan = resolve(proposal, self.layer)
        if isinstance(plan, Clarification):
            return plan.message
        if isinstance(plan, Refusal):
            return plan.reason
        return plan, {c.role: run(c.template_id, dict(c.params)) for c in plan.calls}

    @exact
    def _headline(
        self, kpi: str, pair: PeriodPair, run: CachedRunner, b: EvidenceBundle
    ) -> Comparison:
        got = self._execute(compare(kpi, pair), run)
        if isinstance(got, str):
            raise NotAssessed(got)
        _, res = got
        for role in ("main", "previous"):
            if res[role].metadata["row_count"] == 0:
                raise NotAssessed("no data for a period (not zero: nothing to measure)")
        cur, prev = ops.kpi_value(res["main"], b), ops.kpi_value(res["previous"], b)
        b.findings.clear()  # supporting values, not findings of their own
        return ops.compare(cur, prev, b, record=False)

    def _material(self, head: Comparison, pair: PeriodPair, b: EvidenceBundle) -> bool | None:
        unit = head.current.unit
        ctx = Ctx("diagnosis", pair, self.config, b, {})
        if unit in ("currency", "count"):
            if head.previous.value is not None and head.previous.value <= 0:
                return None  # no relative change: materiality not assessable, breakdown still runs
            return amount_material(head, ctx)
        if unit == "days":
            if head.absolute.value is None:
                raise NotAssessed("the change is not measurable in both periods")
            return abs(head.absolute.value) >= self.config.diagnostics.days_min_abs_change
        return rate_material(head, self.config.materiality.rate)

    @exact
    def _dimension(  # noqa: PLR0911, PLR0917 (one exit per reason a dimension is not decomposed)
        self,
        kpi: str,
        pair: PeriodPair,
        dp: DimensionPlan,
        run: CachedRunner,
        head: Comparison,
        b: EvidenceBundle,
        budget: int,
    ) -> DimensionResult:
        def out(status: Any, reason: str, calls: int = 0) -> DimensionResult:
            return DimensionResult(dp.label, dp.breakdown, status, reason, calls=calls)

        extra = {"session_dimension": dp.session_dimension} if dp.session_dimension else {}
        proposal = explain(kpi, dp.breakdown, pair, **extra)
        plan = resolve(proposal, self.layer)
        if isinstance(plan, (Clarification, Refusal)):
            why = plan.message if isinstance(plan, Clarification) else plan.reason
            return out("unavailable", why)
        template = self.layer.templates[plan.calls[0].template_id]
        if any(p in template.params for p in MONTH_PARAMS) and not _whole_months(pair):
            return out("not_decomposable", "this breakdown is approved for whole calendar months "
                                           "only")  # fmt: skip
        if len(plan.calls) > budget:
            return out("not_examined", "template-call budget reached")
        before = run.calls
        try:
            res: dict[str, TemplateResult] = {
                c.role: run(c.template_id, dict(c.params)) for c in plan.calls
            }
        except AgentError as exc:  # a technical failure is never a business finding
            return out("failed", f"query failed ({exc.code})", run.calls - before)
        calls = run.calls - before
        if any(res[r].metadata["row_count"] == 0 for r in ("main", "previous")):
            return out("not_decomposable", "no rows for a period (not zero: nothing to measure)",
                       calls)  # fmt: skip
        partial = ResultView(res["main"]).partial or ResultView(res["previous"]).partial
        try:
            d = explain_change(
                res["main"], res["previous"], b,
                current_total=head.current, previous_total=head.previous,
                top=self.config.diagnostics.top_segments if partial else None,
            )  # fmt: skip
        except AnalysisError as exc:
            return out("not_decomposable", exc.detail, calls)
        # exact up to 50-digit division residue (the 7D composer's own exactness tolerance)
        if abs(d.reconciliation_difference) > EXACT:
            return out("failed", "the decomposition did not reconcile", calls)
        return self._describe(dp, plan.calls[0].template_id, d, res, b, calls)

    def _describe(  # noqa: PLR0917 (private assembly step)
        self,
        dp: DimensionPlan,
        template_id: str,
        d: Decomposition,
        res: dict[str, TemplateResult],
        b: EvidenceBundle,
        calls: int,
    ) -> DimensionResult:
        def contributor(s: SegmentChange) -> Contributor:
            share = s.share_of_change.id if s.share_of_change.value is not None else None
            return Contributor(
                s.change.subject_label, s.change.id, share,
                s.rate.id if s.rate else None, s.mix.id if s.mix else None,
            )  # fmt: skip

        def size(s: SegmentChange) -> Decimal:
            return abs(s.change.value or Decimal(0))

        pos = sorted((s for s in d.segments if (s.change.value or 0) > 0), key=lambda s: -size(s))
        neg = sorted((s for s in d.segments if (s.change.value or 0) < 0), key=lambda s: -size(s))
        zero = len(d.segments) - len(pos) - len(neg)
        total = d.total_change
        unit = total.unit

        def summed(op: str, items: list[SegmentChange], name: str) -> Evidence | None:
            if not items:
                return None
            value = sum((s.change.value or Decimal(0) for s in items), Decimal(0))
            return derived(b, total, op, value, unit=unit, inputs=tuple(s.change.id for s in items),
                           name=name)  # fmt: skip

        pos_ev = summed("positive_contribution_sum", pos, f"{total.metric_name}, positive "
                                                         "contributions")  # fmt: skip
        neg_ev = summed("negative_contribution_sum", neg, f"{total.metric_name}, negative "
                                                          "contributions")  # fmt: skip
        k = self.config.diagnostics.contributors_shown
        listed = pos[:k] + neg[:k]
        movement = [size(s) for s in d.segments]
        if d.residual is not None and d.residual.value is not None:
            movement.append(abs(d.residual.value))
        everything = sum(movement, Decimal(0))
        conc_ev = None
        if everything > 0:
            conc_ev = derived(
                b, total, "share:contribution_concentration",
                sum((size(s) for s in listed), Decimal(0)) / everything, unit="share",
                inputs=tuple(s.change.id for s in listed)
                + ((d.residual.id,) if d.residual is not None else ()),
                name=f"{total.metric_name}, share of absolute movement in the listed segments",
            )  # fmt: skip
        rate_ev = mix_ev = None
        if d.method == "rate_mix":
            rates = [s.rate for s in d.segments if s.rate is not None]
            mixes = [s.mix for s in d.segments if s.mix is not None]
            rate_ev = derived(b, total, "rate_component_sum",
                              sum((e.value or Decimal(0) for e in rates), Decimal(0)), unit=unit,
                              inputs=tuple(e.id for e in rates),
                              name=f"{total.metric_name}, summed own-rate component")  # fmt: skip
            mix_ev = derived(b, total, "mix_component_sum",
                             sum((e.value or Decimal(0) for e in mixes), Decimal(0)), unit=unit,
                             inputs=tuple(e.id for e in mixes),
                             name=f"{total.metric_name}, summed volume-mix component")  # fmt: skip
        st = self._dimension_statements(dp, d, pos[:k], neg[:k], pos_ev, neg_ev, conc_ev,
                                        rate_ev, mix_ev)  # fmt: skip
        minimum = self.config.materiality.segment_rate.min_population
        one_period, small = self._segment_quality(res, minimum)
        limits: list[str] = []
        # the 7D decomposition records "<period>_total_difference" on its total-change evidence
        # (Phase 9F fix: this was read from the period values, so the gap was never disclosed)
        q = (dict(d.total_change.quality) | dict(d.current_value.quality)
             | dict(d.previous_value.quality))  # fmt: skip
        if any(key.endswith("_total_difference") for key in q):
            limits.append(f"The {dp.label} segments do not add up exactly to the headline value; "
                          "the difference is recorded in the evidence quality.")  # fmt: skip
        if d.residual is not None:
            limits.append("Only the sellers in the ranked list are broken down; the rest are "
                          "grouped as all other sellers.")  # fmt: skip
        if one_period:
            limits.append(f"Some {dp.label} segments appear in one period only.")
        if small:
            limits.append(f"Some {dp.label} segments are below the minimum segment population; "
                          "their contributions are small-sample measurements.")  # fmt: skip
        if total.value == 0:
            limits.append("The net change is zero, so shares of the change are undefined.")
        return DimensionResult(
            label=dp.label, breakdown=dp.breakdown, status="decomposed", method=d.method,
            template_id=template_id, total_change_id=total.id,
            positives=tuple(contributor(s) for s in pos),
            negatives=tuple(contributor(s) for s in neg),
            zero_segments=zero, residual_id=d.residual.id if d.residual is not None else None,
            positive_sum_id=pos_ev.id if pos_ev else None,
            negative_sum_id=neg_ev.id if neg_ev else None,
            concentration_id=conc_ev.id if conc_ev else None,
            rate_sum_id=rate_ev.id if rate_ev else None, mix_sum_id=mix_ev.id if mix_ev else None,
            reconciliation_difference=str(d.reconciliation_difference),
            one_period_segments=one_period, small_segments=small, statements=tuple(st),
            limitations=tuple(limits), verification=self._verify(tuple(st), b), calls=calls,
        )  # fmt: skip

    def _dimension_statements(  # noqa: PLR0917 (one sentence per evidence group)
        self,
        dp: DimensionPlan,
        d: Decomposition,
        pos: list[SegmentChange],
        neg: list[SegmentChange],
        pos_ev: Evidence | None,
        neg_ev: Evidence | None,
        conc_ev: Evidence | None,
        rate_ev: Evidence | None,
        mix_ev: Evidence | None,
    ) -> list[Statement]:
        total = d.total_change
        st: list[Statement] = []
        net = total.value or Decimal(0)
        # segments moving with the net change first, then the ones offsetting it; with no net
        # change there is no "with" or "against" (shares of the change are undefined)
        with_net, against = (pos, neg) if net > 0 else (neg, pos) if net < 0 else (pos + neg, [])
        for s, offsetting in [(x, False) for x in with_net] + [(x, True) for x in against]:
            share = (
                f", or {P(s.share_of_change)} of the net change"
                if s.share_of_change.value is not None
                else ""
            )
            split = (
                f": own-rate effect {P(s.rate)}, volume-mix effect {P(s.mix)}"
                if s.rate is not None and s.mix is not None
                else ""
            )
            if offsetting:
                text = (
                    f"By {dp.label}, {P(s.change, 'subject')} moved against the net change, "
                    f"accounting for {P(s.change)}{share}{split}."
                )
            else:
                text = (
                    f"By {dp.label}, {P(s.change, 'subject')} accounted for {P(s.change)} of the "
                    f"change in {P(total, 'metric')}{share}{split}."
                )
            st.append(Statement("measured", text))

        def say(text: str) -> None:
            st.append(Statement("measured", text))

        if pos_ev is not None and neg_ev is not None:
            say(
                f"Positive {dp.label} contributions summed to {P(pos_ev)} and negative "
                f"contributions to {P(neg_ev)}, so segments offset each other."
            )
        elif pos_ev is not None:
            say(f"All {dp.label} contributions were positive, summing to {P(pos_ev)}.")
        elif neg_ev is not None:
            say(f"All {dp.label} contributions were negative, summing to {P(neg_ev)}.")
        if d.residual is not None:
            say(
                f"By {dp.label}, {P(d.residual, 'subject')} accounted for {P(d.residual)}, not "
                "broken down further."
            )
        if rate_ev is not None and mix_ev is not None:
            say(
                f"Summed over {dp.label} segments, own-rate effects were {P(rate_ev)} and "
                f"volume-mix effects {P(mix_ev)}."
            )
        if conc_ev is not None:
            say(
                f"The {dp.label} segments listed above hold {P(conc_ev)} of the absolute segment "
                "movement."
            )
        say(f"The net change of {P(total, 'metric')} across {dp.label} segments was {P(total)}.")
        return st

    @staticmethod
    def _segment_quality(
        res: dict[str, TemplateResult], minimum: int
    ) -> tuple[tuple[str, ...], tuple[str, ...]]:
        cur, prev = ResultView(res["main"]), ResultView(res["previous"])
        s1 = {cur.subject(r): r for r in cur.records}
        s0 = {prev.subject(r): r for r in prev.records}
        if cur.partial or prev.partial:
            one: set[Any] = set()  # outside the ranked lists: part of "all other sellers"
        else:
            one = set(s1) ^ set(s0)
        small = set()
        if cur.records and "denominator" in cur.records[0]:
            for subj in set(s1) | set(s0):
                for rows in (s1, s0):
                    r = rows.get(subj)
                    den = to_decimal(r.get("denominator")) if r is not None else None
                    if r is not None and den is not None and den < minimum:
                        small.add(subj)
        label = lambda subj: ", ".join(v for _, v in subj)  # noqa: E731
        return tuple(sorted(map(label, one))), tuple(sorted(map(label, small)))

    def _summary(
        self, kpi: str, pair: PeriodPair, head: Comparison, report: DiagnosticReport
    ) -> tuple[tuple[Statement, ...], tuple[Investigation, ...]]:
        st = [
            Statement("observed", change_sentence(head)),
            Statement(
                "hypothesis",
                "Measured contributions show where the change occurred; they do not establish "
                "why it occurred, and dimensions examined separately can overlap.",
            ),
            Statement(
                "recommendation", "Review the monthly trend of this KPI across both periods."
            ),
        ]
        inv: list[Investigation] = [
            Investigation("Monthly trend across both periods",
                          trend(kpi, pair.previous_start, pair.current_end)),
        ]  # fmt: skip
        best = report.decomposed[0] if report.decomposed else None
        if best is not None and best.breakdown == "top_category":
            lead = (best.positives + best.negatives)[:1]
            seller = next((t for t in self.layer.templates_for(kpi) if t.breakdown == "seller"),
                          None)  # fmt: skip
            if lead and seller is not None and "top_category" in seller.params:
                cat = report.bundle.items[lead[0].change_id].subject[0][1]
                inv.append(Investigation(
                    "Sellers within the first product category listed",
                    IntentProposal(intent="ranking", kpi=kpi, breakdown="seller",
                                   top_category=cat, period=cur_period(pair), order="top"),
                ))  # fmt: skip
                st.append(Statement("recommendation", "Rank sellers within the first product "
                                                      "category listed above."))  # fmt: skip
        if best is not None and best.breakdown == "session_dimension":
            sd = next(k for k, v in LABELS.items() if v == best.label)
            inv.append(Investigation(
                f"Monthly trend by {best.label}",
                IntentProposal(intent="trend", kpi=kpi, session_dimension=sd,
                               period=cur_period(pair)),
            ))  # fmt: skip
            st.append(Statement("recommendation", f"Review the monthly trend by {best.label}."))
        valid = tuple(i for i in inv if isinstance(resolve(i.proposal, self.layer), Plan))
        return tuple(st), valid

    @staticmethod
    def _verify(statements: tuple[Statement, ...], b: EvidenceBundle) -> Verification:
        from mgip.agent.verify import PLACEHOLDER  # noqa: PLC0415

        texts = [s.text for s in statements]
        cited = {m.group(1) for t in texts for m in PLACEHOLDER.finditer(t)} & set(b.items)
        caveats = tuple(sorted(b.required_caveats(cited)))
        draft = Draft(texts[0] if texts else "", tuple(texts[1:]), caveats, b.disclaimer)
        return verify(draft, b)
