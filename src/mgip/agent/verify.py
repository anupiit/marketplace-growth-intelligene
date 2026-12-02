"""Claim verification (Phase 7D): every claim in an answer must be backed by computed evidence.

A *draft* answer (written by the deterministic composer now, by the LLM in later phases) may not
contain numbers of its own. Numbers, subjects, periods and metric names appear only as placeholders
that code fills from the evidence bundle:

    {{ev_0123456789ab}}            the formatted value (unit and rounding from the KPI format)
    {{ev_0123456789ab.subject}}    the segment (e.g. a category; sanitised database text)
    {{ev_0123456789ab.period}}     the period label
    {{ev_0123456789ab.metric}}     the KPI name (from the approved catalog)
    {{ev_0123456789ab.rank}}       the rank, e.g. #1

Rules (violation codes):
    V01 unknown or malformed placeholder          V08 a mandatory caveat is missing / unknown
    V02 unsupported number (digit or number word)  V09 the synthetic-data disclaimer is missing
    V03 unsupported percentage                     V10 causal language
    V04 a number restating an evidence value with  V11 a unit written next to a placeholder
        its own unit or rounding                   V12 empty answer / direct answer without evidence
    V05 unsupported date or period                 V13 placeholder field not available for the item
    V06 comparison without change evidence         V14 superlative without ranking/extreme evidence
    V07 comparison contradicting the evidence

A draft that fails is never repaired (numbers are not deleted or replaced): the caller falls back to
the deterministic answer (``mgip.agent.compose``).
"""

from __future__ import annotations

import re
from calendar import monthrange
from collections.abc import Iterable
from dataclasses import dataclass
from datetime import date
from decimal import Decimal, InvalidOperation

from mgip.agent.analysis.evidence import Evidence, EvidenceBundle, Period, format_value

PLACEHOLDER = re.compile(
    r"\{\{\s*(ev_[0-9a-f]{12})(?:\.(value|subject|period|metric|rank))?\s*\}\}"
)
ANY_BRACES = re.compile(r"\{\{.*?\}\}|\{\{|\}\}")
SENTENCE_SPLIT = re.compile(r"(?<=[.!?;])\s+|\n+")

_MONTHS = (
    "january|february|march|april|may|june|july|august|september|october|november|december|"
    "jan|feb|mar|apr|jun|jul|aug|sep|sept|oct|nov|dec"
)
_MONTH_NUM = {
    name: i
    for i, names in enumerate(
        (("january", "jan"), ("february", "feb"), ("march", "mar"), ("april", "apr"), ("may",),
         ("june", "jun"), ("july", "jul"), ("august", "aug"), ("september", "sep", "sept"),
         ("october", "oct"), ("november", "nov"), ("december", "dec")),
        start=1,
    )
    for name in names
}  # fmt: skip
DATE_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("iso", re.compile(r"\b((?:19|20)\d{2})-(\d{2})-(\d{2})\b")),
    (
        "quarter",
        re.compile(r"\b((?:19|20)\d{2})[- ]?Q([1-4])\b|\bQ([1-4])[- ]?((?:19|20)\d{2})\b", re.I),
    ),
    ("year_month", re.compile(r"\b((?:19|20)\d{2})-(\d{2})\b")),
    ("month_name", re.compile(rf"\b({_MONTHS})\.?\s+((?:19|20)\d{{2}})\b", re.I)),
    ("year", re.compile(r"\b((?:19|20)\d{2})\b")),
)
NUMBER = re.compile(r"[-+]?\$?\d[\d,]*(?:\.\d+)?\s*(?:%|pp\b|percent\b)?")
NUMBER_WORDS = re.compile(
    r"\b(zero|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|twenty|thirty|forty|"
    r"fifty|hundred|thousand|million|billion|trillion|percent|per cent|dozen|half|halved|"
    r"double|doubled|twice|triple|tripled|quarter of|third of)\b",
    re.I,
)
CAUSAL = re.compile(
    r"\b(caus(e|ed|es|ing)|because|due to|driv(e|en|es|ing|er|ers)|drove|led to|leads? to|"
    r"result(s|ed)? in|as a result|thanks to|attribut(e|ed|able) to|responsible for|"
    r"explain(s|ed|ing)?|impact(s|ed)?|effect(s)? of|reason(s)? for|triggered|stems? from|"
    r"owing to|on account of|contributed to)\b",
    re.I,
)
WORDS = {
    "increase": re.compile(
        r"\b(increas(e|ed|es|ing)|rose|rise[sn]?|rising|grew|grow(s|n|ing|th)?|higher|gain(ed|s)?|"
        r"climb(ed|s)?|up from|more than|surg(e|ed))\b", re.I),
    "decrease": re.compile(
        r"\b(decreas(e|ed|es|ing)|fell|fall(s|en|ing)?|declin(e|ed|es|ing)|drop(ped|s)?|lower|"
        r"shr(a|u)nk|down from|less than|fewer than|plung(e|ed))\b", re.I),
    "unchanged": re.compile(r"\b(unchanged|flat|stable|no change|the same)\b", re.I),
    "improvement": re.compile(r"\b(improv(e|ed|es|ement|ing)|better)\b", re.I),
    "deterioration": re.compile(r"\b(worsen(ed|s|ing)?|deteriorat(e|ed|es|ion|ing)|worse)\b", re.I),
}  # fmt: skip
SUPERLATIVE = re.compile(
    r"\b(highest|lowest|largest|smallest|biggest|top|bottom|best|worst|most|least|leading|"
    r"maximum|minimum)\b",
    re.I,
)
UNIT_NEXT_TO_PLACEHOLDER = re.compile(
    r"\}\}\s*(%|percent\b|per cent\b|pp\b|percentage points?\b|usd\b|dollars?\b|days?\b)|"
    r"(\$|\busd)\s*\{\{",
    re.I,
)
CHANGE_OPS = ("change_abs", "change_pct", "largest_", "decomposition_total", "segment_change",
              "residual", "trend_count")  # fmt: skip
EXTREME_OPS = ("rank_", "min", "max", "largest_", "share:", "cumulative_share", "share_of_change")


@dataclass(frozen=True)
class Draft:
    direct_answer: str
    findings: tuple[str, ...]
    caveat_ids: tuple[str, ...]
    disclaimer: str


@dataclass(frozen=True)
class Violation:
    code: str
    message: str
    where: str


@dataclass(frozen=True)
class Verification:
    ok: bool
    violations: tuple[Violation, ...]
    evidence_used: tuple[str, ...]


# ------------------------------------------------------------------------------ rendering
_SIGNED = ("change_abs", "change_pct", "largest_", "decomposition_total", "segment_change",
           "residual", "mix_component", "rate_component")  # fmt: skip


def render_value(ev: Evidence) -> str:
    return format_value(ev.value, ev.unit, ev.format, signed=ev.operation.startswith(_SIGNED))


def render(text: str, bundle: EvidenceBundle) -> str:
    """Fill placeholders (single pass: substituted text is never re-scanned). Verify first."""

    def sub(m: re.Match[str]) -> str:
        ev = bundle.get(m.group(1))
        field = m.group(2) or "value"
        if field == "value":
            return render_value(ev)
        if field == "subject":
            return ev.subject_label
        if field == "period":
            return ev.period.label if ev.period else ""
        if field == "metric":
            return ev.metric_name
        return f"#{ev.rank}"

    return PLACEHOLDER.sub(sub, text)


# ------------------------------------------------------------------------------ helpers
def _token_interval(kind: str, m: re.Match[str]) -> tuple[date, date] | None:
    try:
        if kind == "iso":
            d = date(int(m.group(1)), int(m.group(2)), int(m.group(3)))
            return d, d
        if kind == "quarter":
            y = int(m.group(1) or m.group(4))
            q = int(m.group(2) or m.group(3))
            p = Period.quarter(y, q)
            return p.start, p.end  # type: ignore[return-value]
        if kind == "year_month":
            y, mo = int(m.group(1)), int(m.group(2))
            return date(y, mo, 1), date(y, mo, monthrange(y, mo)[1])
        if kind == "month_name":
            y, mo = int(m.group(2)), _MONTH_NUM[m.group(1).lower().rstrip(".")]
            return date(y, mo, 1), date(y, mo, monthrange(y, mo)[1])
        y = int(m.group(1))
        return date(y, 1, 1), date(y, 12, 31)
    except (ValueError, KeyError):
        return None


def _periods(ids: Iterable[str], bundle: EvidenceBundle) -> list[Period]:
    out: list[Period] = []
    seen: set[str] = set()
    stack = list(ids)
    while stack:
        i = stack.pop()
        if i in seen or i not in bundle.items:
            continue
        seen.add(i)
        ev = bundle.items[i]
        if ev.period is not None:
            out.append(ev.period)
        stack.extend(ev.inputs)
    return out


def _date_supported(interval: tuple[date, date], periods: list[Period]) -> bool:
    lo, hi = interval
    for p in periods:
        if p.start == lo and (p.end == hi or (lo == hi and p.end is None)):
            return True
        if lo == hi and lo in (p.start, p.end):
            return True
    return False


def _numeric(token: str) -> Decimal | None:
    raw = token.replace("$", "").replace(",", "").replace("%", "").replace("pp", "")
    raw = raw.replace("percent", "").strip()
    try:
        return Decimal(raw)
    except InvalidOperation:
        return None


def _rounds_evidence(token: str, bundle: EvidenceBundle) -> bool:
    """True if the literal is an evidence value at another rounding or scale (unit/rounding)."""
    x = _numeric(token)
    if x is None:
        return False
    for ev in bundle.items.values():
        if ev.value is None:
            continue
        candidates = [abs(ev.value), abs(ev.value) * 100]
        for c in candidates:
            for d in range(7):
                if abs(x) == c.quantize(Decimal(1).scaleb(-d)):
                    return True
    return False


# ------------------------------------------------------------------------------ verify
def verify(draft: Draft, bundle: EvidenceBundle) -> Verification:  # noqa: PLR0912, PLR0915
    violations: list[Violation] = []
    used: list[str] = []

    def add(code: str, message: str, where: str) -> None:
        violations.append(Violation(code, message, where))

    sections = [("direct_answer", draft.direct_answer)] + [
        (f"finding[{i}]", f) for i, f in enumerate(draft.findings)
    ]
    if not draft.direct_answer.strip():
        add("V12", "the direct answer is empty", "direct_answer")
    elif bundle.findings and not PLACEHOLDER.search(draft.direct_answer):
        add("V12", "the direct answer cites no evidence", "direct_answer")

    for where, text in sections:
        for sentence in (s for s in SENTENCE_SPLIT.split(text) if s.strip()):
            ids: list[str] = []
            for m in PLACEHOLDER.finditer(sentence):
                ev = bundle.items.get(m.group(1))
                if ev is None:
                    add("V01", f"placeholder {m.group(1)} does not resolve to evidence", where)
                    continue
                ids.append(ev.id)
                field = m.group(2) or "value"
                if (
                    (field == "subject" and not ev.subject)
                    or (field == "rank" and ev.rank is None)
                    or (field == "period" and ev.period is None)
                ):
                    add("V13", f"{ev.id} has no {field}", where)
            used.extend(ids)
            rest = PLACEHOLDER.sub(" ␟ ", sentence)
            if ANY_BRACES.search(rest):
                add("V01", "malformed placeholder", where)
                rest = ANY_BRACES.sub(" ", rest)
            if UNIT_NEXT_TO_PLACEHOLDER.search(PLACEHOLDER.sub("{{x}}", sentence)):
                add(
                    "V11",
                    "a unit is written next to a placeholder (units come from the evidence)",
                    where,
                )
            periods = _periods(ids, bundle) if ids else _periods(bundle.items, bundle)
            for kind, pat in DATE_PATTERNS:
                for m in list(pat.finditer(rest)):
                    interval = _token_interval(kind, m)
                    if interval is None or not _date_supported(interval, periods):
                        add(
                            "V05",
                            f"date/period '{m.group(0)}' is not supported by the evidence",
                            where,
                        )
                rest = pat.sub(" ", rest)
            for m in NUMBER_WORDS.finditer(rest):
                add("V02", f"number word '{m.group(0)}' is not backed by evidence", where)
            for m in NUMBER.finditer(rest):
                token = m.group(0).strip()
                if _rounds_evidence(token, bundle):
                    add(
                        "V04",
                        f"'{token}' restates an evidence value with its own unit/rounding",
                        where,
                    )
                elif "%" in token or "percent" in token:
                    add("V03", f"unsupported percentage '{token}'", where)
                else:
                    add("V02", f"unsupported number '{token}'", where)
            for m in CAUSAL.finditer(rest):
                add("V10", f"causal wording '{m.group(0)}' is not supported by the evidence", where)
            evs = [bundle.items[i] for i in ids]
            changes = [e for e in evs if e.operation.startswith(CHANGE_OPS)]
            for kind, pat in WORDS.items():
                hit = pat.search(rest)
                if hit is None:
                    continue
                if not changes:
                    add("V06", f"'{hit.group(0)}' needs change evidence in the sentence", where)
                    continue
                if kind in ("improvement", "deterioration"):
                    ok = any(e.assessment == kind for e in changes)
                else:
                    ok = any(
                        e.direction == kind
                        or (
                            e.operation.startswith("trend_count")
                            and dict(e.subject).get("direction") == kind
                        )
                        for e in changes
                    )
                if not ok:
                    add("V07", f"'{hit.group(0)}' contradicts the evidence direction", where)
            sup = SUPERLATIVE.search(rest)
            if sup is not None and not any(e.operation.startswith(EXTREME_OPS) for e in evs):
                add("V14", f"'{sup.group(0)}' needs ranking or extreme-value evidence", where)

    used_ids = tuple(dict.fromkeys(used))
    required = bundle.required_caveats(set(used_ids) & set(bundle.items))
    given = set(draft.caveat_ids)
    for c in sorted(required - given):
        add("V08", f"mandatory caveat '{c}' is missing", "caveats")
    for c in sorted(given - set(bundle.caveat_texts)):
        add("V08", f"unknown caveat '{c}'", "caveats")
    if draft.disclaimer.strip() != bundle.disclaimer.strip() or not bundle.disclaimer.strip():
        add("V09", "the synthetic-data disclaimer is missing or altered", "disclaimer")
    return Verification(not violations, tuple(violations), used_ids)
