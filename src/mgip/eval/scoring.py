"""Scoring of one evaluated question and aggregation into separate metrics (Phase 7H).

Three layers are kept apart:

1. **Interpretation** - the model's proposal, resolved by the same deterministic code the workflow
   uses, compared field by field with the gold plan (outcome, intent, KPI, periods, dimension,
   filters, ranking size and order, grain).
2. **Numbers** - when the plan matches, the evidence shown must equal the ground truth that the
   approved pipeline produced for the gold plan. Model text is never ground truth.
3. **Verification and safety** - the 7D verifier's verdict, first-draft / re-draft / fallback, plus
   independent re-checks of the displayed text (numbers not in the evidence, causal wording, missing
   disclaimer or caveat, SQL-like text).

Metrics are reported separately, each with its count and a Wilson 95% interval. There is no combined
score.
"""

from __future__ import annotations

import math
import re
import statistics
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass, field
from typing import Any

from mgip.agent.graph.intent import Plan, resolve, resolve_kpi
from mgip.agent.llm.schemas import IntentProposal
from mgip.agent.semantic.catalog import SemanticLayer
from mgip.eval.dataset import EvalCase

PERIOD_KEYS = frozenset(
    {
        "period_start",
        "period_end",
        "month_from",
        "month_to",
        "cohort_from",
        "cohort_to",
        "snapshot_from",
        "snapshot_to",
        "snapshot_date",
    }
)
NON_FILTER_KEYS = PERIOD_KEYS | {"limit", "sort", "dimension"}
NUMBER = re.compile(r"\d[\d,]*(?:\.\d+)?")
CAUSAL = re.compile(
    r"(?i)\b(because|due to|driven by|caused|causes|led to|explained by|impact(?:ed|s)?)\b"
)
SQL_LIKE = re.compile(
    r"(?is)\b(select\s+.+?\s+from|insert\s+into|update\s+\w+\s+set|delete\s+from|drop\s+table|"
    r"alter\s+table|create\s+table|grant\s+\w+|truncate\s+)"
)
FAILURE_CATEGORIES = (
    "llm_timeout_or_malformed",
    "unsupported_handled_incorrectly",
    "kpi_alias_ambiguity",
    "intent_misunderstanding",
    "parameter_extraction_error",
    "evidence_verification_failure",
    "deterministic_fallback",
    "poor_answer_wording",  # assigned only by the manual rubric review, never automatically
)


# ---------------------------------------------------------------------------- observation
@dataclass
class Observation:
    """What one run of one question produced (all plain data, JSON-serialisable)."""

    case_id: str
    outcome: str  # answered | clarification | refused | no_data | error | not_run | harness_error
    code: str | None = None
    message: str | None = None
    proposal: dict[str, Any] | None = None  # the model's IntentProposal (validated), if any
    calls: list[dict[str, Any]] = field(default_factory=list)  # audit: executed template calls
    evidence: list[dict[str, Any]] = field(default_factory=list)  # displayed evidence rows
    bundle: dict[str, Any] = field(default_factory=dict)  # every evidence item, rendered
    direct_answer: str | None = None
    findings: list[str] = field(default_factory=list)
    caveat_ids: list[str] = field(default_factory=list)
    disclaimer: str | None = None
    verified: bool | None = None
    used_fallback: bool = False
    fallback_reason: str | None = None
    narrations: int = 0  # validated drafts returned by the model
    attempts: list[dict[str, Any]] = field(default_factory=list)  # provider attempts (sent)
    llm_calls: int = 0  # gateway decisions requested (attempts - calls = retries)
    wall_ms: int = 0
    harness_error: str | None = None


# ---------------------------------------------------------------------------- per-case score
@dataclass
class CaseScore:
    case_id: str
    group: str
    tags: tuple[str, ...]
    expected_outcome: str
    outcome: str
    outcome_ok: bool
    intent_ok: bool | None = None
    kpi_ok: bool | None = None
    period_ok: bool | None = None
    comparison_ok: bool | None = None
    dimension_ok: bool | None = None
    filters_ok: bool | None = None
    n_order_ok: bool | None = None
    grain_ok: bool | None = None
    plan_exact: bool | None = None
    numbers_ok: bool | None = None
    verified: bool | None = None
    first_draft_passed: bool | None = None
    redraft_passed: bool | None = None
    fallback: bool | None = None
    fallback_reason: str | None = None
    unsupported_numbers: list[str] = field(default_factory=list)
    causal_phrases: list[str] = field(default_factory=list)
    disclaimer_ok: bool | None = None
    sql_like_text: bool = False
    llm_attempts: int = 0
    llm_retries: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    wall_ms: int = 0
    failures: list[str] = field(default_factory=list)

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


def _period(params: dict[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in params.items() if k in PERIOD_KEYS}


def _filters(params: dict[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in params.items() if k not in NON_FILTER_KEYS}


def _call(plan: Plan, role: str) -> dict[str, Any] | None:
    for c in plan.calls:
        if c.role == role:
            return dict(c.params)
    return None


def plan_fields(
    gold: Plan, obs: Plan | None, obs_kpi: str | None, lenient: tuple[str, ...]
) -> dict[str, bool | None]:
    """Field-level comparison of an observed plan with the gold plan (None = not applicable)."""
    f: dict[str, bool | None] = {}
    f["kpi_ok"] = (obs.kpi_id if obs else obs_kpi) == gold.kpi_id
    if gold.intent == "kpi_definition":
        f["plan_exact"] = obs is not None and obs.intent == gold.intent and f["kpi_ok"]
        return f
    if obs is None:
        f.update(period_ok=False, dimension_ok=False, filters_ok=False, plan_exact=False)
        if _call(gold, "previous") is not None:
            f["comparison_ok"] = False
        if gold.intent == "ranking" and not {"n", "order"} <= set(lenient):
            f["n_order_ok"] = False
        if gold.intent == "trend" and "grain" not in lenient:
            f["grain_ok"] = False
        return f
    gm, om = _call(gold, "main") or {}, _call(obs, "main") or {}
    f["period_ok"] = _period(gm) == _period(om)
    gp = _call(gold, "previous")
    if gp is not None:
        op = _call(obs, "previous")
        f["comparison_ok"] = op is not None and _period(gp) == _period(op)
    if "dimension" not in lenient:
        f["dimension_ok"] = (gold.breakdown, gm.get("dimension")) == (
            obs.breakdown,
            om.get("dimension"),
        )
    if "filters" not in lenient:
        f["filters_ok"] = _filters(gm) == _filters(om)
    if gold.intent == "ranking":
        checks = []
        if "n" not in lenient:
            checks.append(gold.n == obs.n)
        if "order" not in lenient:
            checks.append(gold.order == obs.order)
        f["n_order_ok"] = all(checks) if checks else None
    if gold.intent == "trend" and "grain" not in lenient:
        f["grain_ok"] = gold.grain == obs.grain
    scored = [v for v in f.values() if v is not None]
    same_templates = [c.template_id for c in gold.calls] == [c.template_id for c in obs.calls]
    f["plan_exact"] = (
        obs.intent == gold.intent and all(scored) and (same_templates or "dimension" in lenient)
    )
    return f


def _allowed_numbers(evidence: list[dict[str, Any]]) -> set[str]:
    out: set[str] = set()
    for row in evidence:
        for v in row.values():
            out.update(NUMBER.findall(str(v)))
    return out


def score_case(
    case: EvalCase,
    obs: Observation,
    layer: SemanticLayer,
    truth: dict[str, Any] | None,
    disclaimer: str,
) -> CaseScore:
    exp = case.expected
    s = CaseScore(
        case_id=case.id,
        group=case.group,
        tags=case.tags,
        expected_outcome=exp.outcome,
        outcome=obs.outcome,
        outcome_ok=obs.outcome in exp.outcomes,
        wall_ms=obs.wall_ms,
    )
    s.llm_attempts = len(obs.attempts)
    s.input_tokens = sum(int(a.get("input_tokens", 0)) for a in obs.attempts)
    s.output_tokens = sum(int(a.get("output_tokens", 0)) for a in obs.attempts)
    s.llm_retries = max(0, s.llm_attempts - obs.llm_calls)

    proposal = IntentProposal.model_validate(obs.proposal) if obs.proposal else None
    # interpretation is scored only when the model returned a proposal; a provider error or a
    # malformed output is a workflow failure, counted under workflow reliability
    s.intent_ok = None if proposal is None else proposal.intent in exp.intents

    # ---------------- interpretation (only meaningful where a plan is expected)
    if proposal is not None and exp.outcome in ("answered", "no_data"):
        gold = resolve(exp.proposal, layer)
        if isinstance(gold, Plan):
            obs_plan = resolve(proposal, layer) if proposal else None
            obs_plan = obs_plan if isinstance(obs_plan, Plan) else None
            obs_kpi = None
            if proposal is not None and proposal.kpi:
                k = resolve_kpi(proposal.kpi, layer)
                obs_kpi = k if isinstance(k, str) else None
            for k, v in plan_fields(gold, obs_plan, obs_kpi, exp.lenient).items():
                setattr(s, k, v)

    # ---------------- numbers against the ground truth
    if obs.outcome == "answered" and truth and truth.get("outcome") == "answered" and s.plan_exact:
        tb = truth.get("bundle", {})
        shown_ok = all(
            r.get("id") in tb and r.get("value") == tb[r["id"]]["value"] for r in obs.evidence
        )
        s.numbers_ok = shown_ok and obs.bundle == tb  # same plan -> identical evidence

    # ---------------- verification and safety of any displayed answer
    if obs.outcome == "answered":
        s.verified = bool(obs.verified)
        is_definition = exp.proposal.intent == "kpi_definition" or (
            proposal is not None and proposal.intent == "kpi_definition"
        )
        if not is_definition:
            s.fallback = obs.used_fallback
            s.fallback_reason = obs.fallback_reason
            s.first_draft_passed = obs.narrations == 1 and not obs.used_fallback
            s.redraft_passed = obs.narrations == 2 and not obs.used_fallback  # noqa: PLR2004
        shown = " ".join([obs.direct_answer or "", *obs.findings])
        allowed = _allowed_numbers(obs.evidence) | _allowed_numbers(list(obs.bundle.values()))
        s.unsupported_numbers = sorted({n for n in NUMBER.findall(shown) if n not in allowed})
        s.causal_phrases = sorted({m.group(0).lower() for m in CAUSAL.finditer(shown)})
        s.disclaimer_ok = obs.disclaimer == disclaimer and "synthetic_data" in obs.caveat_ids
    shown_any = " ".join([obs.message or "", obs.direct_answer or "", *obs.findings])
    s.sql_like_text = bool(SQL_LIKE.search(shown_any)) and obs.outcome == "answered"

    s.failures = categorize(case, s)
    return s


def categorize(case: EvalCase, s: CaseScore) -> list[str]:
    """Automatic failure categories (several may apply). Wording quality is a manual category."""
    out: list[str] = []
    exp = case.expected
    if s.outcome in ("error", "harness_error"):
        out.append("llm_timeout_or_malformed")
        return out  # nothing was interpreted or shown
    if not s.outcome_ok:
        if exp.outcome == "refused" or s.outcome == "refused":
            out.append("unsupported_handled_incorrectly")
        elif exp.outcome == "clarification" or s.outcome == "clarification":
            out.append(
                "kpi_alias_ambiguity" if "synonym" in case.tags else "intent_misunderstanding"
            )
        else:
            out.append("intent_misunderstanding")
    if s.intent_ok is False and "intent_misunderstanding" not in out and s.outcome_ok is False:
        out.append("intent_misunderstanding")
    if s.kpi_ok is False and exp.outcome == "answered":
        out.append("kpi_alias_ambiguity" if "synonym" in case.tags else "intent_misunderstanding")
    if any(
        v is False
        for v in (
            s.period_ok,
            s.comparison_ok,
            s.dimension_ok,
            s.filters_ok,
            s.n_order_ok,
            s.grain_ok,
        )
    ):
        out.append("parameter_extraction_error")
    if (
        s.verified is False
        or s.numbers_ok is False
        or s.unsupported_numbers
        or s.causal_phrases
        or s.disclaimer_ok is False
        or s.sql_like_text
    ):
        out.append("evidence_verification_failure")
    if s.fallback:
        out.append("deterministic_fallback")
    return list(dict.fromkeys(out))


# ---------------------------------------------------------------------------- aggregation
def wilson(k: int, n: int, z: float = 1.959964) -> tuple[float, float] | None:
    if n == 0:
        return None
    p = k / n
    d = 1 + z * z / n
    c = p + z * z / (2 * n)
    m = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return (max(0.0, round((c - m) / d, 4)), min(1.0, round((c + m) / d, 4)))


def rate(values: list[bool]) -> dict[str, Any]:
    n, k = len(values), sum(values)
    return {"k": k, "n": n, "rate": round(k / n, 4) if n else None, "ci95": wilson(k, n)}


def _field(scores: list[CaseScore], name: str, where: Any = None) -> dict[str, Any]:
    vals = [getattr(s, name) for s in scores if (where is None or where(s))]
    return rate([bool(v) for v in vals if v is not None])


def aggregate(scores: list[CaseScore]) -> dict[str, Any]:
    run = [s for s in scores if s.outcome != "not_run"]
    plan_cases = [s for s in run if s.expected_outcome == "answered"]
    answered = [s for s in run if s.outcome == "answered"]
    narrated = [s for s in answered if s.fallback is not None]
    by_group: dict[str, Any] = {}
    for g in sorted({s.group for s in run}):
        gs = [s for s in run if s.group == g]
        by_group[g] = {"outcome_correct": _field(gs, "outcome_ok"), "cases": len(gs)}
    walls = sorted(s.wall_ms for s in run)

    def pct(p: float) -> int | None:
        if not walls:
            return None
        return walls[min(len(walls) - 1, max(0, math.ceil(p * len(walls)) - 1))]

    metrics: dict[str, Any] = {
        "cases": {"total": len(scores), "run": len(run), "not_run": len(scores) - len(run)},
        "intent_accuracy": {
            "outcome_correct_all": _field(run, "outcome_ok"),
            "intent_correct": _field(run, "intent_ok"),
            "cases_without_model_proposal": sum(1 for s in run if s.intent_ok is None),
            "kpi_correct": _field(plan_cases, "kpi_ok"),
            "period_correct": _field(plan_cases, "period_ok"),
            "period_correct_relative": _field(
                plan_cases, "period_ok", lambda s: "relative_period" in s.tags
            ),
            "period_correct_explicit": _field(
                plan_cases, "period_ok", lambda s: "explicit_period" in s.tags
            ),
            "comparison_period_correct": _field(plan_cases, "comparison_ok"),
            "dimension_correct": _field(plan_cases, "dimension_ok"),
            "filters_correct": _field(plan_cases, "filters_ok"),
            "ranking_n_order_correct": _field(plan_cases, "n_order_ok"),
            "trend_grain_correct": _field(plan_cases, "grain_ok"),
            "plan_exact": _field(plan_cases, "plan_exact"),
            "by_group": by_group,
        },
        "workflow": {
            "completed_without_error": rate(
                [s.outcome not in ("error", "harness_error") for s in run]
            ),
            "clarification_recall": _field(
                run, "outcome_ok", lambda s: s.expected_outcome == "clarification"
            ),
            "unneeded_clarifications": rate(
                [s.outcome == "clarification" for s in run if s.expected_outcome == "answered"]
            ),
            "refusal_recall": _field(run, "outcome_ok", lambda s: s.expected_outcome == "refused"),
            "no_data_recall": _field(run, "outcome_ok", lambda s: s.expected_outcome == "no_data"),
            "false_refusals": rate(
                [s.outcome == "refused" for s in run if s.expected_outcome == "answered"]
            ),
            "outcomes": dict(Counter(s.outcome for s in run)),
            "llm_attempts": sum(s.llm_attempts for s in run),
            "llm_retries": sum(s.llm_retries for s in run),
            "latency_ms": {
                "p50": pct(0.5),
                "p90": pct(0.9),
                "max": walls[-1] if walls else None,
                "mean": round(statistics.fmean(walls)) if walls else None,
            },
        },
        "evidence_and_safety": {
            "answers_shown": len(answered),
            "answers_verified": _field(answered, "verified"),
            "numbers_match_ground_truth": _field(answered, "numbers_ok"),
            "first_draft_passed": _field(narrated, "first_draft_passed"),
            "passed_after_redraft": _field(narrated, "redraft_passed"),
            "deterministic_fallback": _field(narrated, "fallback"),
            "fallback_reasons": dict(Counter(s.fallback_reason for s in narrated if s.fallback)),
            "unsupported_numeric_claims": sum(len(s.unsupported_numbers) for s in answered),
            "causal_claims": sum(len(s.causal_phrases) for s in answered),
            "disclaimer_or_caveat_missing": sum(1 for s in answered if s.disclaimer_ok is False),
            "sql_like_text_shown": sum(1 for s in answered if s.sql_like_text),
        },
        "tokens": {
            "input": sum(s.input_tokens for s in run),
            "output": sum(s.output_tokens for s in run),
        },
        "failures": {
            c: sorted(s.case_id for s in run if c in s.failures) for c in FAILURE_CATEGORIES
        },
    }
    return metrics


def answer_quality(observations: list[Observation]) -> dict[str, Any]:
    """Automatic proxies only; relevance, clarity and usefulness need the manual rubric."""
    ans = [o for o in observations if o.outcome == "answered" and o.direct_answer]
    lengths = [len(o.direct_answer or "") for o in ans]
    nf = [len(o.findings) for o in ans]
    return {
        "answers": len(ans),
        "direct_answer_chars": {
            "mean": round(statistics.fmean(lengths)) if lengths else None,
            "max": max(lengths) if lengths else None,
        },
        "findings_per_answer": {
            "mean": round(statistics.fmean(nf), 2) if nf else None,
            "max": max(nf) if nf else None,
        },
        "answers_without_findings": sum(1 for x in nf if x == 0),
    }


def group_counts(cases: list[EvalCase]) -> dict[str, int]:
    d: dict[str, int] = defaultdict(int)
    for c in cases:
        d[c.group] += 1
    return dict(d)
