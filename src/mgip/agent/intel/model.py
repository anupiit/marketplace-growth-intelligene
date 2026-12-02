"""Typed output of the insight engine (Phase 9B).

An insight is a *judgement over existing evidence*: a rule id, the evidence ids it rests on and the
thresholds it was judged against. Every number an insight shows is an evidence placeholder resolved
from the engine's own :class:`~mgip.agent.analysis.evidence.EvidenceBundle`; statements carry no
literal numbers and are checked by the unchanged Phase 7D verifier.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from datetime import date
from typing import Any, Literal

from mgip.agent.analysis.evidence import EvidenceBundle
from mgip.agent.llm.schemas import IntentProposal
from mgip.agent.verify import Verification, render

StatementKind = Literal["observed", "measured", "hypothesis", "recommendation"]
Status = Literal["fired", "not_fired", "not_assessed", "not_applicable", "unavailable", "rejected"]

KIND_HEADINGS: dict[StatementKind, str] = {
    "observed": "Observed",
    "measured": "Measured contributions",
    "hypothesis": "Possible explanations (not established by this data)",
    "recommendation": "Suggested next investigation",
}


@dataclass(frozen=True)
class PeriodPair:
    """The current period and the period it is compared with (inclusive dates)."""

    current_start: date
    current_end: date
    previous_start: date
    previous_end: date

    def __post_init__(self) -> None:
        if self.current_start > self.current_end or self.previous_start > self.previous_end:
            raise ValueError("a period starts after it ends")
        if self.previous_end >= self.current_start:
            raise ValueError("the comparison period must end before the current period starts")

    @staticmethod
    def year_on_year(start: date, end: date) -> PeriodPair:
        return PeriodPair(start, end, start.replace(year=start.year - 1), _minus_year(end))

    @property
    def label(self) -> str:
        return (
            f"{self.current_start.isoformat()}..{self.current_end.isoformat()} vs "
            f"{self.previous_start.isoformat()}..{self.previous_end.isoformat()}"
        )


def _minus_year(d: date) -> date:
    try:
        return d.replace(year=d.year - 1)
    except ValueError:  # 29 February
        return d.replace(year=d.year - 1, day=28)


@dataclass(frozen=True)
class Statement:
    kind: StatementKind
    text: str  # placeholders only ({{ev_…}}); never a literal number


@dataclass(frozen=True)
class Investigation:
    """A suggested next question, as a proposal the approved resolver turns into a plan."""

    text: str
    proposal: IntentProposal


@dataclass(frozen=True)
class Insight:
    id: str
    rule_id: str
    rules_version: int
    title: str
    materiality: Literal["material"]
    provisional: bool
    current_period: str
    comparison_period: str
    kpis: tuple[str, ...]
    value_evidence: tuple[str, ...]  # the KPI values the insight is about
    evidence_ids: tuple[str, ...]  # every evidence item it cites (values, changes, contributions)
    segments: tuple[str, ...]  # subjects (carriers, categories, reasons) the insight names
    statements: tuple[Statement, ...]
    limitations: tuple[str, ...]
    caveat_ids: tuple[str, ...]
    investigations: tuple[Investigation, ...]
    thresholds: tuple[tuple[str, str], ...]  # the configured thresholds it was judged against
    verification: Verification
    # Phase 9C: root-cause exploration of the insight's KPI (own bundle), only when it decomposed
    diagnosis: DiagnosticReport | None = None

    def by_kind(self, kind: StatementKind) -> tuple[Statement, ...]:
        return tuple(s for s in self.statements if s.kind == kind)


@dataclass(frozen=True)
class RuleOutcome:
    rule_id: str
    status: Status
    reason: str
    insight: Insight | None = None
    # the quantities the rule compared with its thresholds (diagnostics; not user-facing text)
    measures: tuple[tuple[str, str], ...] = ()


@dataclass
class InsightReport:
    """All rule outcomes of one run, with the engine's own evidence bundle."""

    pair: PeriodPair
    rules_version: int
    bundle: EvidenceBundle
    outcomes: list[RuleOutcome] = field(default_factory=list)
    priority: tuple[str, ...] = ()

    @property
    def insights(self) -> list[Insight]:
        order = {r: i for i, r in enumerate(self.priority)}
        found = [o.insight for o in self.outcomes if o.insight is not None]
        return sorted(found, key=lambda x: (order.get(x.rule_id, 99), x.id))

    def to_markdown(self) -> str:
        b = self.bundle
        out = [
            f"## Insights ({self.pair.label})",
            "",
            "_Rule-based screening against business materiality thresholds (rules version "
            f"{self.rules_version}); not a statistical significance test._",
            "",
        ]
        if not self.insights:
            out += ["No insight met its materiality thresholds.", ""]
        for ins in self.insights:
            flag = " (provisional: recent refunds or returns may still arrive)" * ins.provisional
            out += [f"### {ins.title}{flag}", ""]
            for kind, heading in KIND_HEADINGS.items():
                items = ins.by_kind(kind)
                if items:
                    out += [f"**{heading}**", ""]
                    out += [f"- {render(s.text, b)}" for s in items]
                    out.append("")
            if ins.limitations:
                out += ["**Limitations**", ""] + [f"- {x}" for x in ins.limitations] + [""]
            out += ["**Caveats**", ""] + [f"- {b.caveat_texts[c]}" for c in ins.caveat_ids] + [""]
        out.append(f"_{b.disclaimer}_")
        return "\n".join(out)


# ---------------------------------------------------------------------------- Phase 9C
DimensionStatus = Literal["decomposed", "not_decomposable", "not_examined", "unavailable", "failed"]
DiagnosisStatus = Literal["diagnosed", "no_material_change", "not_assessed", "unsupported"]


@dataclass(frozen=True)
class Contributor:
    subject: str
    change_id: str  # segment_change evidence: the measured contribution to the change
    share_id: str | None  # share_of_change evidence (undefined when the net change is zero)
    rate_id: str | None = None  # rate/mix decomposition: own-rate effect
    mix_id: str | None = None  # rate/mix decomposition: volume-mix effect


@dataclass(frozen=True)
class DimensionResult:
    """One breakdown dimension of a diagnosis."""

    label: str  # e.g. "carrier", "session channel"
    breakdown: str
    status: DimensionStatus
    reason: str = ""
    method: Literal["additive", "rate_mix"] | None = None
    template_id: str | None = None
    total_change_id: str | None = None
    positives: tuple[Contributor, ...] = ()  # largest first
    negatives: tuple[Contributor, ...] = ()  # largest magnitude first
    zero_segments: int = 0
    residual_id: str | None = None  # "all other sellers": the part not broken down further
    positive_sum_id: str | None = None
    negative_sum_id: str | None = None
    concentration_id: str | None = None  # share of absolute movement in the listed segments
    rate_sum_id: str | None = None
    mix_sum_id: str | None = None
    reconciliation_difference: str | None = None  # SUM(parts) - change; "0" for exact
    one_period_segments: tuple[str, ...] = ()
    small_segments: tuple[str, ...] = ()
    statements: tuple[Statement, ...] = ()
    limitations: tuple[str, ...] = ()
    verification: Verification | None = None
    calls: int = 0

    @property
    def offsetting(self) -> bool:
        return bool(self.positives) and bool(self.negatives)


@dataclass
class DiagnosticReport:
    """Where a KPI changed between two periods, by every approved dimension examined (never why)."""

    kpi: str
    pair: PeriodPair
    status: DiagnosisStatus
    reason: str
    bundle: EvidenceBundle
    rules_version: int
    headline_ids: tuple[str, ...] = ()  # previous, current, change_abs, change_pct
    material: bool | None = None  # None: not assessable (e.g. non-positive baseline)
    dimensions: list[DimensionResult] = field(default_factory=list)
    statements: tuple[Statement, ...] = ()
    investigations: tuple[Investigation, ...] = ()
    limitations: tuple[str, ...] = ()
    verification: Verification | None = None
    # performance (not user-facing findings)
    template_calls: int = 0
    queries: int = 0
    cache_hits: int = 0
    elapsed_ms: int = 0

    @property
    def ranking(self) -> list[str]:
        """Decomposed dimensions, the most concentrated movement first."""
        done = [d for d in self.dimensions if d.status == "decomposed"]

        def key(d: DimensionResult) -> tuple[int, Any, str]:
            ev = self.bundle.items.get(d.concentration_id or "")
            v = ev.value if ev is not None else None
            return (v is None, -(v or 0), d.label)

        return [d.label for d in sorted(done, key=key)]

    @property
    def decomposed(self) -> list[DimensionResult]:
        order = {label: i for i, label in enumerate(self.ranking)}
        return sorted((d for d in self.dimensions if d.status == "decomposed"),
                      key=lambda d: order[d.label])  # fmt: skip

    def to_markdown(self) -> str:
        b = self.bundle
        out = [
            f"## Root-cause exploration: {self.kpi} ({self.pair.label})",
            "",
            "_Measured contributions show where a change occurred, not why it occurred._",
            "",
        ]
        if self.status != "diagnosed":
            out += [f"No breakdown: {self.reason}", ""]
        for s in self.statements:
            if s.kind == "observed":
                out.append(f"- {render(s.text, b)}")
        out.append("")
        for d in self.decomposed:
            method = {"additive": "additive split", "rate_mix": "own-rate and volume-mix split"}
            out += [f"### By {d.label} ({method.get(d.method or '', '')})", ""]
            out += [f"- {render(s.text, b)}" for s in d.statements]
            out += [f"- _{x}_" for x in d.limitations]
            out.append("")
        skipped = [d for d in self.dimensions if d.status != "decomposed"]
        if skipped:
            out += ["### Not decomposed", ""]
            out += [f"- {d.label}: {d.status.replace('_', ' ')} ({d.reason})" for d in skipped]
            out.append("")
        kinds: tuple[StatementKind, ...] = ("hypothesis", "recommendation")
        for kind in kinds:
            items = [s for s in self.statements if s.kind == kind]
            if items:
                out += [f"**{KIND_HEADINGS[kind]}**", ""]
                out += [f"- {render(s.text, b)}" for s in items] + [""]
        if self.limitations:
            out += ["**Limitations**", ""] + [f"- {x}" for x in self.limitations] + [""]
        out.append(f"_{b.disclaimer}_")
        return "\n".join(out)


def insight_id(rule_id: str, version: int, pair: PeriodPair, segments: tuple[str, ...]) -> str:
    blob = json.dumps(
        {"rule": rule_id, "v": version, "pair": pair.label, "segments": sorted(segments)},
        sort_keys=True,
    )
    return "in_" + hashlib.sha256(blob.encode()).hexdigest()[:12]
