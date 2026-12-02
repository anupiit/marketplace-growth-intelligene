"""Deterministic validation of the model's intent proposal (Phase 7E).

The model proposes an :class:`~mgip.agent.llm.schemas.IntentProposal`; this module decides. Every
field is checked against the Phase 7C catalog and template registry:

* a KPI resolves only through the catalog (id or exact alias). Terms that name several KPIs
  ("revenue", "sales", ...) need a clarification. A name the catalog does not know is refused; it is
  never guessed;
* the breakdown and filters must be offered by an approved template. An unsupported dimension is
  refused with the catalog's reason, never replaced by another dimension;
* periods are ISO dates mapped onto the template's own period parameters; parameter values are
  validated with the 7C ``bind_params`` before anything runs;
* whether a KPI is additive or a ratio is never the model's decision: the analysis layer reads it
  from the approved definitions.

The result is a :class:`Plan` (template ids and parameters only, no SQL), a :class:`Clarification`
or a :class:`Refusal`.
"""

from __future__ import annotations

import hashlib
from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import date
from typing import Any, Literal

from mgip.agent.errors import AgentError, ErrorCode
from mgip.agent.llm.schemas import IntentProposal, PeriodProposal
from mgip.agent.semantic.catalog import SemanticLayer
from mgip.agent.semantic.templates import QueryTemplate, bind_params

# Everyday words that cover several approved KPIs: the user must choose (never silently picked).
AMBIGUOUS_TERMS: dict[str, tuple[str, ...]] = {
    "revenue": ("gmv", "nmv", "net_revenue"),
    "sales": ("gmv", "nmv"),
    "retention": ("cohort_retention_rate", "repeat_purchase_rate_90d"),
    "delivery": ("on_time_delivery_rate", "avg_delivery_days"),
    "margin": ("gross_margin_rate", "take_rate"),
    "conversion": ("session_conversion_rate", "cart_abandonment_rate"),
    "customer value": ("customer_nmv_12m", "aov"),
}
PERIOD_PARAMS = (
    ("period_start", "period_end", False),
    ("month_from", "month_to", True),
    ("cohort_from", "cohort_to", True),
    ("snapshot_from", "snapshot_to", True),
)
TEMPORAL_BREAKDOWNS = ("month", "cohort", "snapshot", "session_dimension_month")
DEFAULT_N = 10
MAX_N = 100
SELLER_LIMIT_MARGIN = 5
# the filter that selects ONE row of a breakdown (a value for one category / seller / value)
KEY_FILTER = {
    "top_category": "top_category",
    "seller": "seller_id",
    "session_dimension": "dimension_value",
}  # fetch a few extra sellers so ties at the cut-off are visible


@dataclass(frozen=True)
class QueryCall:
    role: Literal["main", "previous", "total_current", "total_previous"]
    template_id: str
    params: dict[str, Any]


@dataclass(frozen=True)
class Plan:
    intent: str
    kpi_id: str
    breakdown: str | None = None
    calls: tuple[QueryCall, ...] = ()
    grain: Literal["month", "quarter"] = "month"
    order: Literal["top", "bottom"] = "top"
    n: int = DEFAULT_N
    notes: tuple[str, ...] = field(default_factory=tuple)


@dataclass(frozen=True)
class Clarification:
    message: str
    missing: tuple[str, ...] = ()


@dataclass(frozen=True)
class Refusal:
    code: ErrorCode
    reason: str  # user-facing: fixed wording, never the rejected input
    # internal, structured (audit only): a reason id and facts about the rejected input that do
    # not reveal it (length, sha256 prefix). Never shown to the user or sent to a model.
    detail: Mapping[str, Any] = field(default_factory=dict)


Resolution = Plan | Clarification | Refusal


def _names(layer: SemanticLayer, ids: tuple[str, ...]) -> str:
    return "; ".join(f"{layer.definition(i).name} ({i})" for i in ids)


def resolve_kpi(text: str | None, layer: SemanticLayer) -> str | Clarification | Refusal:
    if not text or not text.strip():
        return Clarification("Which KPI do you mean? " + _names(layer, layer.kpi_ids), ("kpi",))
    needle = " ".join(text.strip().lower().replace("_", " ").split())
    if needle.replace(" ", "_") in layer.kpi_ids:
        return needle.replace(" ", "_")
    found = layer.find_kpi(needle)
    if found:
        return found
    for term, ids in AMBIGUOUS_TERMS.items():
        if needle == term or needle in (f"total {term}", f"the {term}"):
            return Clarification(
                f"'{term}' can mean several KPIs: {_names(layer, ids)}. Which one?", ("kpi",)
            )
    # P9-G03: the KPI field is model output derived from untrusted text (it may hold SQL or an
    # injected instruction), so the message never repeats it; the audit keeps a fingerprint only
    return Refusal(
        ErrorCode.E_SCOPE,
        UNKNOWN_KPI_MESSAGE + ", ".join(layer.definition(i).name for i in layer.kpi_ids) + ".",
        {"reason": "unknown_kpi", **input_fingerprint(text)},
    )


UNKNOWN_KPI_MESSAGE = (
    "The requested KPI or query format is not supported. Please choose one of the 17 approved "
    "KPIs or rephrase your question. Approved KPIs: "
)


def input_fingerprint(text: str) -> dict[str, Any]:
    """Facts about rejected input that do not reveal it (for the audit log only)."""
    digest = hashlib.sha256(text.encode("utf-8", "replace")).hexdigest()
    return {"input_chars": len(text), "input_sha256": digest[:16]}


def _parse_period(p: PeriodProposal | None, what: str) -> tuple[date, date] | Refusal | None:
    if p is None:
        return None
    try:
        start, end = date.fromisoformat(p.start), date.fromisoformat(p.end)
    except ValueError:
        return Refusal(ErrorCode.E_TEMPLATE_PARAM, f"The {what} must be given as calendar dates.")
    if start > end:
        return Refusal(ErrorCode.E_TEMPLATE_PARAM, f"The {what} starts after it ends.")
    return start, end


def _period_params(
    t: QueryTemplate, period: tuple[date, date] | None, proposal: IntentProposal
) -> dict[str, Any] | Clarification:
    out: dict[str, Any] = {}
    if "snapshot_date" in t.params:
        snap = proposal.snapshot_date
        if snap is None and period is not None:
            if period[0].day != 1:
                return Clarification(
                    "This KPI is measured at monthly snapshots (the first day of a month). "
                    "Which snapshot?",
                    ("snapshot_date",),
                )
            snap = period[0].isoformat()
        if snap is not None:
            out["snapshot_date"] = snap
        return out
    if period is None:
        return out
    start, end = period
    for lo, hi, monthly in PERIOD_PARAMS:
        if lo in t.params:
            out[lo] = (start.replace(day=1) if monthly else start).isoformat()
            out[hi] = (end.replace(day=1) if monthly else end).isoformat()
            return out
    return out


def _filters(p: IntentProposal) -> dict[str, Any]:
    f: dict[str, Any] = {}
    if p.top_category is not None:
        f["top_category"] = "_".join(p.top_category.strip().lower().replace("&", " ").split())
    if p.seller_id is not None:
        f["seller_id"] = p.seller_id
    if p.session_dimension is not None:
        f["dimension"] = p.session_dimension
    if p.dimension_value is not None:
        f["dimension_value"] = "_".join(p.dimension_value.strip().lower().split())
    if p.months_since_first_order is not None:
        f["months_since_first_order"] = p.months_since_first_order
    return f


def _breakdown(  # noqa: PLR0911, PLR0912 (one branch per intent shape)
    p: IntentProposal, kpi: str, layer: SemanticLayer, filters: dict[str, Any]
) -> str | Clarification | Refusal:
    offered = {t.breakdown for t in layer.templates_for(kpi)}
    if p.intent in ("kpi_value", "compare_periods"):
        requested: str
        if p.breakdown is not None and p.breakdown != "month":
            requested = p.breakdown
        elif (
            "top_category" in filters
            and "top_category" not in layer.select_template(kpi, "total").params
        ):
            requested = "top_category"  # the value for one category = that category's row
        elif "dimension" in filters:
            requested = "session_dimension"
        elif (
            "seller_id" in filters
            and "seller" in offered
            and "seller_id" not in layer.select_template(kpi, "total").params
        ):
            requested = "seller"
        else:
            requested = "total"
        return requested
    if p.intent == "trend":
        if "dimension" in filters:
            return "session_dimension_month"
        for b in ("month", "cohort", "snapshot"):
            if b in offered:
                return b
        return Refusal(
            ErrorCode.E_UNSUPPORTED, f"{layer.definition(kpi).name} has no approved time series."
        )
    # ranking / contribution / explain_change need a dimension
    if p.breakdown is None:
        dims = sorted(b for b in offered if b not in ("total", *TEMPORAL_BREAKDOWNS))
        return Clarification(
            f"By which dimension? Approved for {layer.definition(kpi).name}: "
            + (", ".join(dims) or "none")
            + ".",
            ("breakdown",),
        )
    if p.breakdown == "session_dimension" and "dimension" not in filters:
        return Clarification(
            "Which session dimension: channel, device_type, landing_page_type or visitor_type?",
            ("session_dimension",),
        )
    if p.intent == "explain_change" and p.breakdown in TEMPORAL_BREAKDOWNS:
        return Refusal(
            ErrorCode.E_UNSUPPORTED, "A change is explained by a dimension, not by time periods."
        )
    return p.breakdown


def resolve(  # noqa: PLR0911, PLR0912, PLR0915 (validation steps in order)
    p: IntentProposal, layer: SemanticLayer
) -> Resolution:
    """Validate a proposal into an executable plan of approved template calls."""
    if p.intent == "unsupported":
        return Refusal(
            ErrorCode.E_SCOPE, "This question is outside the approved KPIs and synthetic dataset."
        )
    if p.intent == "clarify":
        kpi = resolve_kpi(p.kpi, layer) if p.kpi else None
        if isinstance(kpi, (Clarification, Refusal)):
            return kpi
        return Clarification(
            "Please say which KPI, which period and (for rankings or breakdowns) which dimension "
            "you mean.",
            ("question",),
        )
    kpi = resolve_kpi(p.kpi, layer)
    if not isinstance(kpi, str):
        return kpi
    if p.intent == "kpi_definition":
        return Plan("kpi_definition", kpi)

    filters = _filters(p)
    breakdown = _breakdown(p, kpi, layer, filters)
    if not isinstance(breakdown, str):
        return breakdown
    try:
        template = layer.select_template(kpi, breakdown, filters.keys())
    except AgentError as exc:  # unsupported dimension or filter: refused with the catalog's reason
        return Refusal(exc.code, exc.detail)
    if p.intent in ("kpi_value", "compare_periods") and breakdown != "total":
        key = KEY_FILTER.get(breakdown)
        if key is None:
            return Refusal(
                ErrorCode.E_UNSUPPORTED,
                f"A single {breakdown} cannot be selected; ask for the breakdown by "
                f"{breakdown} instead.",
            )
        if key not in filters:
            return Clarification(f"For which {breakdown.replace('_', ' ')}?", (key,))

    period = _parse_period(p.period, "period")
    previous = _parse_period(p.comparison_period, "comparison period")
    for x in (period, previous):
        if isinstance(x, Refusal):
            return x
    if p.intent in ("compare_periods", "explain_change") and (period is None or previous is None):
        return Clarification(
            "Which two periods should be compared?", ("period", "comparison_period")
        )

    n = p.n if p.n is not None else DEFAULT_N
    if p.intent == "ranking" and not 1 <= n <= MAX_N:
        return Refusal(ErrorCode.E_TEMPLATE_PARAM, f"A ranking can show 1 to {MAX_N} items.")
    order: Literal["top", "bottom"] = p.order or "top"

    def params_for(per: tuple[date, date] | None) -> dict[str, Any] | Clarification:
        pp = _period_params(template, per, p)
        if isinstance(pp, Clarification):
            return pp
        out = {**filters, **pp}
        if "limit" in template.params:
            out["limit"] = min(MAX_N, n + SELLER_LIMIT_MARGIN) if p.intent == "ranking" else MAX_N
        if "sort" in template.params:
            out["sort"] = "lowest" if order == "bottom" else "highest"
        return out

    main = params_for(period)  # type: ignore[arg-type]
    if isinstance(main, Clarification):
        return main
    calls = [QueryCall("main", template.id, main)]
    if p.intent in ("compare_periods", "explain_change"):
        prev = params_for(previous)  # type: ignore[arg-type]
        if isinstance(prev, Clarification):
            return prev
        calls.append(QueryCall("previous", template.id, prev))
    if breakdown == "seller" and p.intent in ("contribution", "explain_change"):
        total = layer.select_template(kpi, "total")
        if not set(total.params) >= {k for k in main if k.startswith("period_")}:
            return Refusal(
                ErrorCode.E_UNSUPPORTED, "Seller shares need a KPI total for the same period."
            )
        for role, per in (("total_current", period), ("total_previous", previous)):
            if role == "total_previous" and p.intent != "explain_change":
                continue
            tp = _period_params(total, per, p)  # type: ignore[arg-type]
            if isinstance(tp, Clarification):
                return tp
            calls.append(QueryCall(role, total.id, tp))  # type: ignore[arg-type]
    for c in calls:  # parameter types, ranges and closed value sets (7C registry)
        try:
            bind_params(layer.templates[c.template_id], c.params)
        except AgentError as exc:
            return Refusal(exc.code, exc.detail)
    return Plan(p.intent, kpi, breakdown, tuple(calls), p.grain or "month", order, n)
