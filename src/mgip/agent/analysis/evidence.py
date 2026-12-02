"""Evidence model of the AI analyst (Phase 7D).

Every number the analyst may state is an :class:`Evidence` item computed in Python (exact
``Decimal`` arithmetic) from an actual template result. An item records what was computed
(operation), from what (template ids, parameters, numerator / denominator, input evidence ids), for
which period and subject, with data-quality flags and the caveats that must accompany it. Its id
is a stable hash of those inputs, so the same question over the same data always yields the same
ids.

Text that comes from the database (seller names, category names, dimension values) is untrusted
data: it is sanitised by :func:`safe_text` before it can appear in an answer, and it is only ever
substituted into fixed positions (never interpreted as a placeholder or an instruction).
"""

from __future__ import annotations

import hashlib
import json
import unicodedata
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from datetime import date, timedelta
from decimal import ROUND_HALF_UP, Context, Decimal, localcontext
from functools import wraps
from typing import Any, Literal, ParamSpec, TypeVar

from mgip.agent.errors import AgentError, ErrorCode

# 50 significant digits: far beyond NUMERIC(22,6) sums; divisions are exact to well below a cent
PRECISION = Context(prec=50)

P = ParamSpec("P")
R = TypeVar("R")


def exact(fn: Callable[P, R]) -> Callable[P, R]:
    """Run an analysis operation entirely at PRECISION (no 28-digit default context anywhere)."""

    @wraps(fn)
    def wrapper(*args: P.args, **kwargs: P.kwargs) -> R:
        with localcontext(PRECISION):
            return fn(*args, **kwargs)

    return wrapper


Unit = Literal[
    "currency",  # money (KPI format: currency, decimals)
    "ratio",  # a KPI rate, shown as a percentage
    "count",
    "days",
    "number",  # a plain mean (e.g. the mean of a count column)
    "share",  # part / whole, shown as a percentage
    "percent_change",  # (new - old) / |old|, shown as a signed percentage
    "percentage_points",  # difference of two rates
]
Direction = Literal["increase", "decrease", "unchanged", "undetermined"]

# Caveats introduced by the analysis itself (the KPI caveats come from the business catalog)
ANALYSIS_CAVEATS: dict[str, str] = {
    "measured_not_causal": (
        "Contributions are measured arithmetic shares of a value or of a change; they show where a "
        "change occurred, not what caused it."
    ),
    "pooled_ratio": (
        "Rates over several periods or groups are pooled (total numerator / total denominator), "
        "never averages of rates."
    ),
    "missing_periods": (
        "Some periods have no data; they are reported as missing and are never treated as zero."
    ),
    "incomplete_period": (
        "At least one period is incomplete (not all of its months are present); its value covers "
        "only the months available."
    ),
    "partial_list": (
        "The ranked list covers only the top sellers returned by the query, not all sellers; "
        "values for 'all other' sellers are derived from the totals."
    ),
    "excluded_rows": (
        "Rows whose value is not measurable (blank) were excluded from the calculation, not "
        "counted as zero."
    ),
}


class AnalysisError(AgentError):
    """An operation the data or the KPI definition does not support (never silently guessed)."""

    def __init__(self, detail: str) -> None:
        super().__init__(ErrorCode.E_ANALYSIS, detail)


# ------------------------------------------------------------------------------ numbers
def to_decimal(value: object, what: str = "value") -> Decimal | None:
    """Exact conversion; NULL stays None (never 0)."""
    if value is None:
        return None
    if isinstance(value, bool):
        raise AnalysisError(f"{what} is a boolean, not a number")
    if isinstance(value, Decimal):
        return value
    if isinstance(value, int):
        return Decimal(value)
    if isinstance(value, float):
        return Decimal(repr(value))  # the shortest exact decimal of the double (percentiles)
    if isinstance(value, str):
        try:
            return Decimal(value)
        except ArithmeticError as exc:
            raise AnalysisError(f"{what} is not numeric") from exc
    raise AnalysisError(f"{what} is not numeric ({type(value).__name__})")


def divide(numerator: Decimal | None, denominator: Decimal | None) -> Decimal | None:
    """numerator / denominator; None when either is missing or the denominator is 0."""
    if numerator is None or denominator is None or denominator == 0:
        return None
    with localcontext(PRECISION):
        return numerator / denominator


# ------------------------------------------------------------------------------ text
_INVISIBLE = {"Cc", "Cf", "Co", "Cs", "Zl", "Zp"}
_MARKUP = str.maketrans({c: " " for c in "{}[]<>|`*#\\"})


def safe_text(value: object, limit: int = 80) -> str:
    """Untrusted database text -> inert label: no control / format / bidi characters, no markup,
    no placeholder braces, single spaces, bounded length."""
    text = unicodedata.normalize("NFKC", str(value))
    text = "".join(" " if unicodedata.category(ch) in _INVISIBLE else ch for ch in text)
    text = " ".join(text.translate(_MARKUP).split())
    return text[:limit].rstrip() or "(blank)"


# ------------------------------------------------------------------------------ periods
@dataclass(frozen=True)
class Period:
    start: date | None
    end: date | None  # inclusive
    label: str
    grain: Literal["range", "month", "quarter", "snapshot", "cohort", "comparison"] = "range"

    @staticmethod
    def month(d: date) -> Period:
        return Period(d, _month_end(d), f"{d:%Y-%m}", "month")

    @staticmethod
    def quarter(year: int, q: int) -> Period:
        start = date(year, 3 * q - 2, 1)
        return Period(start, _month_end(date(year, 3 * q, 1)), f"{year}-Q{q}", "quarter")

    @staticmethod
    def cohort(d: date) -> Period:
        return Period(d, _month_end(d), f"cohort {d:%Y-%m}", "cohort")

    @staticmethod
    def snapshot(d: date) -> Period:
        return Period(d, d, f"snapshot {d.isoformat()}", "snapshot")

    @staticmethod
    def span(start: date, end: date) -> Period:
        return Period(start, end, f"{start.isoformat()} to {end.isoformat()}", "range")

    @staticmethod
    def between(previous: Period, current: Period) -> Period:
        return Period(
            previous.start, current.end, f"{previous.label} vs {current.label}", "comparison"
        )


DECEMBER = 12


def next_month(d: date) -> date:
    return date(d.year + (d.month == DECEMBER), d.month % DECEMBER + 1, 1)


def _month_end(d: date) -> date:
    return next_month(d) - timedelta(days=1)


# ------------------------------------------------------------------------------ evidence
@dataclass(frozen=True)
class Evidence:
    id: str
    metric_id: str
    metric_name: str
    operation: str
    value: Decimal | None
    unit: Unit
    format: Mapping[str, Any]
    template_ids: tuple[str, ...]
    period: Period | None
    parameters: Mapping[str, Any]
    subject: tuple[tuple[str, str], ...] = ()
    numerator: Decimal | None = None
    denominator: Decimal | None = None
    inputs: tuple[str, ...] = ()
    direction: Direction | None = None
    assessment: Literal["improvement", "deterioration", "neutral"] | None = None
    rank: int | None = None
    quality: Mapping[str, Any] = field(default_factory=dict)
    caveats: tuple[str, ...] = ()

    @property
    def subject_label(self) -> str:
        return ", ".join(v for _, v in self.subject)

    def formatted(self) -> str:
        return format_value(self.value, self.unit, self.format)

    def as_row(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "metric": self.metric_name,
            "subject": self.subject_label,
            "period": self.period.label if self.period else "",
            "operation": self.operation,
            "value": self.formatted(),
            "numerator": None if self.numerator is None else str(self.numerator),
            "denominator": None if self.denominator is None else str(self.denominator),
            "sources": ", ".join(self.template_ids),
            "quality": dict(self.quality),
        }


def evidence_id(**parts: Any) -> str:
    """Stable id: a hash of everything that determines the value."""
    blob = json.dumps(parts, sort_keys=True, default=str, separators=(",", ":"))
    return "ev_" + hashlib.sha256(blob.encode()).hexdigest()[:12]


def make_evidence(**kw: Any) -> Evidence:
    ident = evidence_id(
        op=kw["operation"],
        metric=kw["metric_id"],
        templates=kw["template_ids"],
        params=kw.get("parameters", {}),
        subject=kw.get("subject", ()),
        period=kw["period"].label if kw.get("period") else None,
        inputs=kw.get("inputs", ()),
        value=None if kw.get("value") is None else str(kw["value"]),
        unit=kw["unit"],
    )
    return Evidence(id=ident, **kw)


# ------------------------------------------------------------------------------ formatting
def _q(value: Decimal, decimals: int) -> Decimal:
    return value.quantize(Decimal(1).scaleb(-decimals), rounding=ROUND_HALF_UP)


def format_value(  # noqa: PLR0911 (one branch per unit)
    value: Decimal | None, unit: Unit, fmt: Mapping[str, Any], *, signed: bool = False
) -> str:
    """Render a value with the KPI's approved format (round half up)."""
    if value is None:
        return "not measurable"
    sign = "+" if signed and value > 0 else ""
    if unit in ("currency",):
        q = _q(value, int(fmt.get("decimals", 2)))
        d = int(fmt.get("decimals", 2))
        body = f"{abs(q):,.{d}f}"
        return f"{'-' if q < 0 else sign}${body}"
    if unit == "count":
        return f"{sign}{_q(value, 0):,.0f}"
    if unit in ("ratio", "share"):
        d = int(fmt.get("decimals", 1)) if unit == "ratio" else 1
        return f"{sign}{_q(value * 100, d):,.{d}f}%"
    if unit == "percent_change":
        return f"{sign}{_q(value * 100, 1):,.1f}%"
    if unit == "percentage_points":
        d = int(fmt.get("decimals", 1))
        return f"{sign}{_q(value * 100, d):,.{d}f} pp"
    d = int(fmt.get("decimals", 2))
    suffix = f" {fmt['suffix']}" if unit == "days" and fmt.get("suffix") else ""
    return f"{sign}{_q(value, d):,.{d}f}{suffix}"


def change_unit(metric_unit: Unit) -> Unit:
    """Unit of an absolute change: rates change in percentage points."""
    return "percentage_points" if metric_unit in ("ratio", "share") else metric_unit


# ------------------------------------------------------------------------------ bundle
@dataclass(frozen=True)
class Finding:
    kind: Literal["value", "comparison", "trend", "ranking", "contribution", "decomposition"]
    evidence_ids: tuple[str, ...]
    details: Mapping[str, Any] = field(default_factory=dict)


@dataclass
class EvidenceBundle:
    """All evidence and findings for one answer, plus the texts needed to compose it."""

    disclaimer: str
    items: dict[str, Evidence] = field(default_factory=dict)
    findings: list[Finding] = field(default_factory=list)
    caveat_texts: dict[str, str] = field(default_factory=lambda: dict(ANALYSIS_CAVEATS))
    definitions: dict[str, dict[str, Any]] = field(default_factory=dict)
    sources: dict[str, dict[str, Any]] = field(default_factory=dict)
    notes: list[str] = field(default_factory=list)

    def __post_init__(self) -> None:
        # the synthetic-data caveat is mandatory even when no result was attached
        self.caveat_texts.setdefault("synthetic_data", self.disclaimer)

    def add(self, ev: Evidence) -> Evidence:
        existing = self.items.get(ev.id)
        if existing is not None and existing != ev:
            raise AnalysisError(f"evidence id collision for {ev.id}")
        self.items[ev.id] = ev
        return ev

    def get(self, evidence_id: str) -> Evidence:
        try:
            return self.items[evidence_id]
        except KeyError as exc:
            raise AnalysisError(f"unknown evidence {evidence_id}") from exc

    def record(self, finding: Finding) -> Finding:
        for i in finding.evidence_ids:
            self.get(i)
        self.findings.append(finding)
        return finding

    def required_caveats(self, ids: set[str] | None = None) -> set[str]:
        """Caveats every answer using these evidence items must carry (all items by default)."""
        use = self.items.values() if ids is None else (self.get(i) for i in ids)
        out = {"synthetic_data"}
        for ev in use:
            out.update(ev.caveats)
        return out
