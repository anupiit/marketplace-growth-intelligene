"""The insight engine (Phase 9B): plan → (injected runner) → detect → verify.

* ``plan``: a rule's proposals go through the approved resolver. The result is template ids and
  parameters only. A Clarification or Refusal makes the rule ``unavailable``, with the catalog's
  reason.
* ``run``: executes the plans through an INJECTED runner (in production, the same Phase 7C
  ``run_template`` as ``mgip_agent`` that the analyst uses: 7B validator, read-only executor, caps).
  Identical calls are made once. The engine itself never touches a database.
* ``from_answer``: judges the results an answered question already fetched (zero extra queries).
* Every insight is verified with the unchanged Phase 7D ``verify`` against the engine's OWN bundle.
  An insight that fails verification is never shown (status ``rejected``).

No language model is involved anywhere.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from datetime import date

from mgip.agent.analysis.evidence import AnalysisError, EvidenceBundle
from mgip.agent.errors import AgentError
from mgip.agent.graph.intent import Clarification, Plan, QueryCall, Refusal, resolve
from mgip.agent.intel.config import InsightConfig, default_insight_config
from mgip.agent.intel.execution import Runner, cached
from mgip.agent.intel.model import Insight, InsightReport, PeriodPair, RuleOutcome, insight_id
from mgip.agent.intel.rules import (
    RULES,
    Ctx,
    Found,
    NotApplicable,
    NotAssessed,
    NotFired,
    RuleSpec,
)
from mgip.agent.semantic.catalog import SemanticLayer
from mgip.agent.semantic.service import TemplateResult
from mgip.agent.verify import PLACEHOLDER, Draft, verify

# the KPI whose movement a fired insight is diagnosed on (Phase 9C)
DIAGNOSIS_KPI = {
    "I01": "nmv",
    "I02": "session_conversion_rate",
    "I03": "gmv",
    "I04": "on_time_delivery_rate",
    "I05": "return_rate",
    "I06": "cancellation_rate",
    "I07": "take_rate",
}

# answered questions whose results ARE a rule's input: (intent, kpi, breakdown) -> (rule, alias)
ANSWER_RULES: dict[tuple[str, str, str], tuple[str, str]] = {
    ("explain_change", "gmv", "seller"): ("I03", "sellers"),
    ("explain_change", "on_time_delivery_rate", "carrier"): ("I04", "carrier"),
    ("explain_change", "return_rate", "top_category"): ("I05", "category"),
    ("explain_change", "cancellation_rate", "cancellation_reason"): ("I06", "reason"),
    ("explain_change", "take_rate", "top_category"): ("I07", "category"),
}


@dataclass(frozen=True)
class RulePlan:
    rule_id: str
    calls: tuple[tuple[str, QueryCall], ...] = ()  # (result key "alias.role", call)
    unavailable: str | None = None


@dataclass
class InsightEngine:
    layer: SemanticLayer
    config: InsightConfig = field(default_factory=default_insight_config)
    rules: Mapping[str, RuleSpec] = field(default_factory=lambda: RULES)

    # ------------------------------------------------------------------ planning
    def plan(self, rule_id: str, pair: PeriodPair) -> RulePlan:
        spec = self.rules[rule_id]
        calls: list[tuple[str, QueryCall]] = []
        for alias, proposal in spec.requests(pair, self.config):
            r = resolve(proposal, self.layer)
            if isinstance(r, (Clarification, Refusal)):
                why = r.message if isinstance(r, Clarification) else r.reason
                return RulePlan(rule_id, unavailable=f"{alias}: {why}")
            calls += [(f"{alias}.{c.role}", c) for c in r.calls]
        return RulePlan(rule_id, tuple(calls))

    # ------------------------------------------------------------------ execution
    def run(
        self,
        pair: PeriodPair,
        runner: Runner,
        rule_ids: tuple[str, ...] | None = None,
        *,
        diagnose: bool = False,
    ) -> InsightReport:
        """Plan, execute through ``runner`` and detect. Identical calls run once.

        ``diagnose=True`` (Phase 9C) adds a root-cause exploration of each fired insight's KPI,
        through the same cached runner, attached only when at least one dimension decomposed.
        """
        report = self._report(pair)
        run = cached(runner, self.layer.templates)
        for rule_id in rule_ids or tuple(self.rules):
            plan = self.plan(rule_id, pair)
            if plan.unavailable is not None:
                report.outcomes.append(RuleOutcome(rule_id, "unavailable", plan.unavailable))
                continue
            results: dict[str, TemplateResult] = {}
            failed: str | None = None
            for key, call in plan.calls:
                try:  # registry-checked and de-duplicated by the shared runner
                    results[key] = run(call.template_id, dict(call.params))
                except AgentError as exc:  # recorded, never turned into a business finding
                    failed = f"{key}: query failed ({exc.code})"
                    break
            if failed is not None:
                report.outcomes.append(RuleOutcome(rule_id, "not_assessed", failed))
                continue
            report.outcomes.append(self.detect(rule_id, pair, results, report.bundle))
        if diagnose:
            self._diagnose(report, run)
        return report

    def _diagnose(self, report: InsightReport, run: Runner) -> None:
        from mgip.agent.intel.diagnose import Diagnoser  # noqa: PLC0415 (diagnose imports rules)

        diagnoser = Diagnoser(self.layer, self.config)
        for i, o in enumerate(report.outcomes):
            if o.insight is None:
                continue
            # the insight already established materiality (e.g. a segment rule), so the headline
            # gate is not applied; the diagnosis is attached only if a dimension decomposed
            d = diagnoser.diagnose(DIAGNOSIS_KPI[o.rule_id], report.pair, run,
                                   require_material=False)  # fmt: skip
            if d.status == "diagnosed" and d.decomposed:
                report.outcomes[i] = replace(o, insight=replace(o.insight, diagnosis=d))

    def from_answer(
        self, plan: Plan, results: Mapping[str, TemplateResult]
    ) -> InsightReport | None:
        """Judge the results of an answered question; no query is made. None if no rule applies."""
        match = ANSWER_RULES.get((plan.intent, plan.kpi_id, plan.breakdown or ""))
        pair = _pair_of(plan)
        if match is None or pair is None:
            return None
        rule_id, alias = match
        report = self._report(pair)
        keyed = {f"{alias}.{role}": res for role, res in results.items()}
        report.outcomes.append(self.detect(rule_id, pair, keyed, report.bundle))
        return report

    # ------------------------------------------------------------------ detection
    def detect(
        self,
        rule_id: str,
        pair: PeriodPair,
        results: Mapping[str, TemplateResult],
        bundle: EvidenceBundle,
    ) -> RuleOutcome:
        ctx = Ctx(rule_id, pair, self.config, bundle, results)
        try:
            found = self.rules[rule_id].detect(ctx)
        except NotApplicable as exc:
            return RuleOutcome(rule_id, "not_applicable", exc.reason)
        except NotAssessed as exc:
            return RuleOutcome(rule_id, "not_assessed", exc.reason)
        except AnalysisError as exc:
            return RuleOutcome(rule_id, "not_assessed", exc.detail)
        if isinstance(found, NotFired):
            return RuleOutcome(rule_id, "not_fired", found.reason, None, _m(found.measures))
        insight = self._assemble(rule_id, pair, found, bundle)
        if not insight.verification.ok:
            codes = ", ".join(sorted({v.code for v in insight.verification.violations}))
            return RuleOutcome(
                rule_id, "rejected", f"failed verification: {codes}", None, _m(found.measures)
            )
        return RuleOutcome(rule_id, "fired", "thresholds met", insight, _m(found.measures))

    def _assemble(
        self, rule_id: str, pair: PeriodPair, found: Found, bundle: EvidenceBundle
    ) -> Insight:
        texts = [s.text for s in found.statements]
        cited = tuple(dict.fromkeys(m.group(1) for t in texts for m in PLACEHOLDER.finditer(t)))
        known = tuple(i for i in cited if i in bundle.items)
        caveats = tuple(sorted(bundle.required_caveats(set(known))))
        observed = [s.text for s in found.statements if s.kind == "observed"]
        others = [s.text for s in found.statements if s.kind != "observed"]
        draft = Draft(
            observed[0] if observed else "", tuple(observed[1:] + others), caveats,
            bundle.disclaimer,
        )  # fmt: skip
        return Insight(
            id=insight_id(rule_id, self.config.version, pair, found.segments),
            rule_id=rule_id,
            rules_version=self.config.version,
            title=found.title,
            materiality="material",
            provisional=found.provisional,
            current_period=f"{pair.current_start.isoformat()} to {pair.current_end.isoformat()}",
            comparison_period=(
                f"{pair.previous_start.isoformat()} to {pair.previous_end.isoformat()}"
            ),
            kpis=found.kpis,
            value_evidence=tuple(e.id for e in found.values),
            evidence_ids=cited,
            segments=found.segments,
            statements=tuple(found.statements),
            limitations=found.limitations,
            caveat_ids=caveats,
            investigations=found.investigations,
            thresholds=found.thresholds,
            verification=verify(draft, bundle),
        )

    def _report(self, pair: PeriodPair) -> InsightReport:
        return InsightReport(
            pair=pair,
            rules_version=self.config.version,
            bundle=EvidenceBundle(self.layer.catalog.synthetic_data_disclaimer),
            priority=self.config.priority,
        )


def _m(measures: Mapping[str, str]) -> tuple[tuple[str, str], ...]:
    return tuple(sorted(measures.items()))


def _pair_of(plan: Plan) -> PeriodPair | None:
    calls = {c.role: c.params for c in plan.calls}
    cur, prev = calls.get("main", {}), calls.get("previous", {})
    keys = ("period_start", "period_end")
    if not all(k in cur and k in prev for k in keys):
        return None
    try:
        return PeriodPair(
            date.fromisoformat(cur["period_start"]),
            date.fromisoformat(cur["period_end"]),
            date.fromisoformat(prev["period_start"]),
            date.fromisoformat(prev["period_end"]),
        )
    except ValueError:  # overlapping or reversed periods: no insight, never an error
        return None
