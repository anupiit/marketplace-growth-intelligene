"""Answer composition (Phase 7D): deterministic, verified answers from an evidence bundle.

``compose(bundle)`` builds a draft from the recorded findings with fixed, neutral wording and
placeholders only (no digits of its own), verifies it with :mod:`mgip.agent.verify` and renders:

1. direct answer, 2. key findings, 3. supporting evidence table, 4. metric definitions used,
5. time period and filter context, 6. limitations and caveats, 7. synthetic-data disclaimer.

A draft supplied by a later phase (the LLM narrative) is verified the same way. If it fails, it is
not repaired: the deterministic answer is returned instead, with the violations recorded
(``used_fallback = True``). No LLM is needed for any of this.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from decimal import Decimal
from typing import Any, Literal

from mgip.agent.analysis.evidence import EvidenceBundle, Finding
from mgip.agent.verify import PLACEHOLDER, Draft, Verification, render, verify

Style = Literal["concise", "detailed"]
CONCISE_FINDINGS = 3
# below this the decomposition is exact (50-digit arithmetic; 1e-20 of a rate or a cent)
EXACT = Decimal("1e-20")


@dataclass(frozen=True)
class Answer:
    style: Style
    direct_answer: str
    key_findings: tuple[str, ...]
    evidence_table: tuple[dict[str, Any], ...]
    definitions: tuple[dict[str, Any], ...]
    context: tuple[str, ...]
    limitations: tuple[str, ...]
    caveats: tuple[dict[str, str], ...]
    disclaimer: str
    verification: Verification
    used_fallback: bool = False
    rejected_draft_violations: tuple[str, ...] = field(default_factory=tuple)

    def to_markdown(self) -> str:
        out = [f"**{self.direct_answer}**", ""]
        if self.key_findings:
            out += ["### Key findings", ""] + [f"- {f}" for f in self.key_findings] + [""]
        if self.evidence_table:
            out += [
                "### Evidence",
                "",
                "| Id | Metric | Subject | Period | Operation | Value | Source |",
                "|---|---|---|---|---|---|---|",
            ]
            out += [
                f"| `{r['id']}` | {r['metric']} | {r['subject']} | {r['period']} "
                f"| {r['operation']} | {r['value']} | `{r['sources']}` |"
                for r in self.evidence_table
            ]
            out.append("")
        if self.definitions:
            out += ["### Definitions used", ""]
            out += [
                f"- **{d['name']}**: {d['business_meaning']} Formula: `{d['formula']}`. "
                f"Numerator: {d['numerator']}. Denominator: {d['denominator'] or 'none'}."
                for d in self.definitions
            ]
            out.append("")
        if self.context:
            out += ["### Period and filters", ""] + [f"- {c}" for c in self.context] + [""]
        if self.limitations or self.caveats:
            out += ["### Limitations and caveats", ""]
            out += [f"- {x}" for x in self.limitations] + [f"- {c['text']}" for c in self.caveats]
            out.append("")
        out += [f"> {self.disclaimer}"]
        return "\n".join(out)


# ------------------------------------------------------------------------------ wording
def _p(evidence_id: str, field_name: str | None = None) -> str:
    return "{{" + evidence_id + (f".{field_name}" if field_name else "") + "}}"


def _sentences(f: Finding, bundle: EvidenceBundle) -> list[str]:  # noqa: PLR0911, PLR0912, PLR0915
    d = f.details
    if f.kind == "value":
        (e,) = f.evidence_ids
        ev = bundle.get(e)
        who = f" for {_p(e, 'subject')}," if ev.subject else ""
        when = f" for {_p(e, 'period')}" if ev.period else ""
        return [f"{_p(e, 'metric')}{who}{when}: {_p(e)}."]
    if f.kind == "comparison":
        cur, prev, ab, rel = f.evidence_ids
        direction = bundle.get(ab).direction
        pct = f" ({_p(rel)})" if bundle.get(rel).value is not None else ""
        if direction == "increase":
            verb = "increased"
        elif direction == "decrease":
            verb = "decreased"
        elif direction == "unchanged":
            return [
                f"{_p(cur, 'metric')} was unchanged ({_p(ab)}) at {_p(cur)} in "
                f"{_p(prev, 'period')} and {_p(cur, 'period')}."
            ]
        else:
            return [
                f"{_p(cur, 'metric')} cannot be compared between {_p(prev, 'period')} and "
                f"{_p(cur, 'period')}: the values are {_p(prev)} and {_p(cur)}."
            ]
        return [
            f"{_p(cur, 'metric')} {verb} from {_p(prev)} ({_p(prev, 'period')}) to {_p(cur)} "
            f"({_p(cur, 'period')}), a change of {_p(ab)}{pct}."
        ]
    if f.kind == "trend":
        first, last = d["first"], d["last"]
        out = [
            f"{_p(first, 'metric')} by {d['grain']}: {_p(first)} in {_p(first, 'period')} and "
            f"{_p(last)} in {_p(last, 'period')}."
        ]
        if d["overall"]:
            ab, rel = d["overall"]
            direction = bundle.get(ab).direction
            verb = {
                "increase": "an increase",
                "decrease": "a decrease",
                "unchanged": "unchanged",
            }.get(str(direction), "not measurable")
            pct = f" ({_p(rel)})" if bundle.get(rel).value is not None else ""
            out.append(f"Over the whole series the change was {_p(ab)}{pct}, {verb}.")
        c = d["counts"]
        out.append(
            f"Period-over-period changes: {_p(c['increase'])} increases, "
            f"{_p(c['decrease'])} decreases, {_p(c['unchanged'])} unchanged and "
            f"{_p(c['undetermined'])} not measurable."
        )
        if d["largest_increase"]:
            li = d["largest_increase"]
            out.append(f"The largest increase was {_p(li)} ({_p(li, 'period')}).")
        if d["largest_decrease"]:
            ld = d["largest_decrease"]
            out.append(f"The largest decrease was {_p(ld)} ({_p(ld, 'period')}).")
        return out
    if f.kind == "ranking":
        ids = f.evidence_ids
        if not ids:
            return []
        word = "Highest" if d["order"] == "top" else "Lowest"
        head = ids[0]
        items = "; ".join(f"{_p(i, 'rank')} {_p(i, 'subject')} {_p(i)}" for i in ids)
        tie = " Equal values share a rank." if d["ties"] else ""
        return [f"{word} {_p(head, 'metric')} ({_p(head, 'period')}): {items}.{tie}"]
    if f.kind == "contribution":
        ids = f.evidence_ids
        what = {
            "value": "",
            "numerator": "the numerator of ",
            "denominator": "the denominator of ",
        }[d["measure"]]
        out = []
        for i in range(0, len(ids), 3):
            part, share, cum = ids[i : i + 3]
            out.append(
                f"{_p(part, 'subject')} accounted for {_p(share)} of {what}"
                f"{_p(part, 'metric')} ({_p(part, 'period')}), {_p(part)}; "
                f"cumulative share {_p(cum)}."
            )
        return out
    if f.kind == "decomposition":
        v0, v1, total = d["previous"], d["current"], d["total_change"]
        out = [
            f"{_p(total, 'metric')} changed by {_p(total)} between {_p(v0, 'period')} and "
            f"{_p(v1, 'period')} (from {_p(v0)} to {_p(v1)})."
        ]
        for change, share, mix, rate in d["segments"]:
            s = f"{_p(change, 'subject')} accounted for {_p(change)} of that change ({_p(share)})"
            if mix and rate:
                s += f": rate component {_p(rate)}, mix component {_p(mix)}"
            out.append(s + ".")
        if d["residual"]:
            r = d["residual"]
            out.append(f"{_p(r, 'subject')} accounted for {_p(r)}.")
        return out
    return []


def deterministic_draft(bundle: EvidenceBundle, style: Style = "concise") -> Draft:
    sentences = [s for f in bundle.findings for s in _sentences(f, bundle)]
    if not sentences:
        return Draft(
            "No measurable result was found for this question.",
            (),
            ("synthetic_data",),
            bundle.disclaimer,
        )
    direct, rest = sentences[0], sentences[1:]
    if style == "concise":
        rest = rest[:CONCISE_FINDINGS]
    used = {m.group(1) for s in [direct, *rest] for m in PLACEHOLDER.finditer(s)}
    caveats = tuple(sorted(bundle.required_caveats(used)))
    return Draft(direct, tuple(rest), caveats, bundle.disclaimer)


# ------------------------------------------------------------------------------ assembly
def _evidence_rows(bundle: EvidenceBundle, used: tuple[str, ...]) -> tuple[dict[str, Any], ...]:
    seen: list[str] = []
    stack = list(used)
    while stack:
        i = stack.pop(0)
        if i in seen or i not in bundle.items:
            continue
        seen.append(i)
        stack.extend(bundle.items[i].inputs)
    rows = []
    for i in seen:
        row = bundle.items[i].as_row()
        row["value"] = render("{{" + i + "}}", bundle)
        rows.append(row)
    return tuple(rows)


def _assemble(
    bundle: EvidenceBundle,
    draft: Draft,
    verification: Verification,
    *,
    style: Style,
    used_fallback: bool,
    rejected: tuple[str, ...],
) -> Answer:
    used = verification.evidence_used
    metrics = {bundle.items[i].metric_id for i in used if i in bundle.items}
    definitions = tuple(
        {"id": k, **{x: v for x, v in bundle.definitions[k].items() if x != "direction"}}
        for k in sorted(metrics)
        if k in bundle.definitions
    )
    context = tuple(
        f"{s['template_id']}: "
        + (
            ", ".join(f"{k}={v}" for k, v in sorted(s["parameters"].items()))
            or "full history, no filters"
        )
        + f". Time basis: {s['time_basis']} Rows: {s['row_count']}"
        + (" (truncated)" if s["truncated"] else "")
        + f". Dataset {s['dataset_run_id']}."
        for s in bundle.sources.values()
    )
    limitations = list(bundle.notes)
    for f in bundle.findings:
        if f.kind == "trend" and f.details.get("missing"):
            limitations.append(
                "Missing periods, not treated as zero: " + ", ".join(f.details["missing"]) + "."
            )
        if (
            f.kind == "decomposition"
            and abs(Decimal(f.details["reconciliation_difference"])) > EXACT
        ):
            limitations.append(
                "The segment contributions differ from the total change by "
                f"{f.details['reconciliation_difference']} (numeric precision)."
            )
    caveats = tuple(
        {"id": c, "text": bundle.caveat_texts[c]}
        for c in draft.caveat_ids
        if c in bundle.caveat_texts
    )
    if style == "concise":
        evidence = _evidence_rows(bundle, used)[: 3 * CONCISE_FINDINGS + 3]
        definitions = definitions[:1]
    else:
        evidence = _evidence_rows(bundle, used)
    return Answer(
        style=style,
        direct_answer=render(draft.direct_answer, bundle),
        key_findings=tuple(render(s, bundle) for s in draft.findings),
        evidence_table=evidence,
        definitions=definitions,
        context=context,
        limitations=tuple(dict.fromkeys(limitations)),
        caveats=caveats,
        disclaimer=bundle.disclaimer,
        verification=verification,
        used_fallback=used_fallback,
        rejected_draft_violations=rejected,
    )


def compose(bundle: EvidenceBundle, style: Style = "concise", draft: Draft | None = None) -> Answer:
    """Verified answer: the supplied draft if it passes verification, else the deterministic one."""
    own = deterministic_draft(bundle, style)
    own_check = verify(own, bundle)
    if not own_check.ok:  # defensive: never show unverified text, even our own
        safe = Draft(
            "The result could not be phrased safely; see the evidence table.",
            (),
            tuple(sorted(bundle.required_caveats())),
            bundle.disclaimer,
        )
        return _assemble(
            bundle,
            safe,
            verify(safe, bundle),
            style=style,
            used_fallback=True,
            rejected=tuple(f"{v.code}: {v.message}" for v in own_check.violations),
        )
    if draft is None:
        return _assemble(bundle, own, own_check, style=style, used_fallback=False, rejected=())
    check = verify(draft, bundle)
    if check.ok:
        return _assemble(bundle, draft, check, style=style, used_fallback=False, rejected=())
    rejected = tuple(f"{v.code} ({v.where}): {v.message}" for v in check.violations)
    return _assemble(bundle, own, own_check, style=style, used_fallback=True, rejected=rejected)
