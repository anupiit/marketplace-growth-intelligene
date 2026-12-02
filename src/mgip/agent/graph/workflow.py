"""LangGraph orchestration of the AI analyst (Phase 7E).

    validate_input -> extract_intent (LLM) -> resolve (code)
        resolve -> answer_definition                                       (definition questions)
        resolve -> execute (7C service via the 7B executor) -> analyze (7D ops)
                -> narrate (LLM) -> compose (7D verify; one re-narration, then deterministic)
        any node -> clarification / refusal / no data / error
    finish: audit record (JSONL) and an AgentResponse

Boundaries:
- Nodes get database results only through an injected ``runner(template_id, params)`` that calls the
  Phase 7C semantic service. The model can never supply a template id, SQL, a table or a column: it
  proposes an intent, and code builds the plan from the approved registry.
- Every number comes from Phase 7D evidence. Every answer is a verified Phase 7D ``compose`` result.
  A draft that fails twice, or a narration failure, falls back to the deterministic answer, and the
  response says so.
- Technical failures (LLM unavailable, database errors) end as ``error`` and are never shown as a
  business result. Unsupported requests are ``refused``; valid requests without data are
  ``no_data``.
"""

from __future__ import annotations

import time
import unicodedata
import uuid
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any, Literal, TypedDict, cast

from langgraph.graph import END, START, StateGraph

from mgip.agent.analysis import ops
from mgip.agent.analysis.decomposition import explain_change
from mgip.agent.analysis.evidence import AnalysisError, Evidence, EvidenceBundle, safe_text
from mgip.agent.audit import AuditLog, question_fingerprint
from mgip.agent.compose import Answer, compose
from mgip.agent.errors import AgentError, ErrorCode
from mgip.agent.graph import prompts
from mgip.agent.graph.intent import Clarification, Plan, Refusal, resolve
from mgip.agent.intel.engine import InsightEngine
from mgip.agent.intel.followups import FollowUpContext, FollowUpGenerator, FollowUpSet, window_of
from mgip.agent.intel.model import InsightReport
from mgip.agent.llm.base import LlmGateway, LlmRequest, LlmResult
from mgip.agent.llm.errors import LlmError
from mgip.agent.llm.schemas import IntentProposal, NarrativeDraft
from mgip.agent.semantic.catalog import SemanticLayer
from mgip.agent.semantic.service import TemplateResult
from mgip.agent.verify import Draft, verify

Outcome = Literal["answered", "clarification", "refused", "no_data", "error"]
Runner = Callable[[str, dict[str, Any]], TemplateResult]
MAX_NARRATIONS = 2  # one draft plus one re-draft with the violations, then the deterministic answer
REFUSAL_CODES = {
    ErrorCode.E_UNSUPPORTED,
    ErrorCode.E_TEMPLATE_PARAM,
    ErrorCode.E_SCOPE,
    ErrorCode.E_ANALYSIS,
}


@dataclass(frozen=True)
class DatasetWindow:
    window_start: str
    data_end: str
    is_synthetic: bool


@dataclass(frozen=True)
class AgentResponse:
    request_id: str
    outcome: Outcome
    message: str
    answer: Answer | None = None
    code: str | None = None
    used_fallback: bool = False
    fallback_reason: str | None = None
    audit_logged: bool = False
    audit_error: str | None = None
    # Phase 9B (optional, off by default): rule-based insights in their OWN evidence bundle; the
    # answer above, its evidence and its verification are never changed by them
    insights: InsightReport | None = None
    # Phase 9D (optional, off by default): suggested next questions, each validated into an approved
    # plan and executable through Backend.ask_guided; nothing is executed until one is chosen
    follow_ups: FollowUpSet | None = None

    def to_markdown(self) -> str:
        body = self.answer.to_markdown() if self.answer else self.message
        if self.outcome == "error":
            body = f"**No answer was produced.** {self.message}"
        return body


class AgentState(TypedDict, total=False):
    request_id: str
    question: str
    style: Literal["concise", "detailed"]
    proposal: IntentProposal
    plan: Plan
    results: dict[str, TemplateResult]
    bundle: EvidenceBundle
    draft: Draft
    answer: Answer
    outcome: Outcome
    code: str
    message: str
    fallback_reason: str
    narrations: int
    violations: list[str]
    llm_calls: list[dict[str, Any]]
    timings: dict[str, int]
    insights: InsightReport
    insights_error: str
    window: DatasetWindow
    follow_ups: FollowUpSet
    follow_ups_error: str
    origin: str
    refusal: dict[str, Any]  # structured refusal detail (audit only; never the rejected text)


@dataclass
class Analyst:
    """One question in, one verified response out. Stateless between questions."""

    layer: SemanticLayer
    gateway: LlmGateway
    runner: Runner
    dataset: Callable[[], DatasetWindow]
    audit: AuditLog | None = None
    insights: InsightEngine | None = None  # Phase 9B; None = disabled (the graph is unchanged)
    followups: FollowUpGenerator | None = None  # Phase 9D; None = disabled (the graph is unchanged)
    _graph: Any = field(init=False, repr=False)

    def __post_init__(self) -> None:
        self._graph = self._build()

    # ------------------------------------------------------------------ public
    def ask(
        self,
        question: str,
        style: Literal["concise", "detailed"] = "concise",
        *,
        origin: str | None = None,
    ) -> AgentResponse:
        request_id = uuid.uuid4().hex
        state: AgentState = {
            "request_id": request_id,
            "question": question,
            "style": style,
            "llm_calls": [],
            "timings": {},
            "narrations": 0,
            "violations": [],
        }
        if origin is not None:  # e.g. a chosen follow-up; recorded in the audit, nothing else
            state["origin"] = origin
        final: AgentState = self._graph.invoke(state)
        return self._finish(final, question)

    # ------------------------------------------------------------------ graph
    def _build(self) -> Any:
        g = StateGraph(AgentState)
        nodes: dict[str, Callable[[AgentState], dict[str, Any]]] = {
            "validate_input": self.n_validate_input,
            "extract_intent": self.n_extract_intent,
            "resolve": self.n_resolve,
            "answer_definition": self.n_answer_definition,
            "execute": self.n_execute,
            "analyze": self.n_analyze,
            "narrate": self.n_narrate,
            "compose": self.n_compose,
        }
        if self._extended:  # optional Phase 9B/9D node, after a verified answer only
            nodes["insights"] = self.n_insights
        for name, fn in nodes.items():
            # LangGraph's node protocols are not expressible for a plain typed callable under mypy
            g.add_node(name, cast(Any, self._timed(name, fn)))
        g.add_edge(START, "validate_input")
        g.add_conditional_edges(
            "validate_input",
            _stop_or("extract_intent"),
            {"end": END, "extract_intent": "extract_intent"},
        )
        g.add_conditional_edges(
            "extract_intent", _stop_or("resolve"), {"end": END, "resolve": "resolve"}
        )
        g.add_conditional_edges(
            "resolve",
            lambda s: (
                "end"
                if "outcome" in s
                else ("answer_definition" if s["plan"].intent == "kpi_definition" else "execute")
            ),
            {"end": END, "answer_definition": "answer_definition", "execute": "execute"},
        )
        # Phase 9D: a definition answer gets follow-ups too (only when the generator is enabled)
        if self.followups is not None:
            g.add_edge("answer_definition", "insights")
        else:
            g.add_edge("answer_definition", END)
        g.add_conditional_edges("execute", _stop_or("analyze"), {"end": END, "analyze": "analyze"})
        g.add_conditional_edges("analyze", _stop_or("narrate"), {"end": END, "narrate": "narrate"})
        g.add_edge("narrate", "compose")
        g.add_conditional_edges(
            "compose",
            lambda s: (
                "narrate"
                if s.get("outcome") is None
                and s.get("draft") is not None
                and s["narrations"] < MAX_NARRATIONS
                else "end"
            ),
            {"narrate": "narrate", "end": "insights" if self._extended else END},
        )
        if self._extended:
            g.add_edge("insights", END)
        return g.compile()

    @property
    def _extended(self) -> bool:
        return self.insights is not None or self.followups is not None

    def _timed(
        self, name: str, fn: Callable[[AgentState], dict[str, Any]]
    ) -> Callable[[AgentState], dict[str, Any]]:
        def node(state: AgentState) -> dict[str, Any]:
            started = time.perf_counter()
            update = fn(state)
            timings = dict(state.get("timings", {}))
            timings[name] = timings.get(name, 0) + int((time.perf_counter() - started) * 1000)
            return {**update, "timings": timings}

        return node

    # ------------------------------------------------------------------ nodes
    def n_validate_input(self, state: AgentState) -> dict[str, Any]:
        q = unicodedata.normalize("NFKC", state["question"] or "")
        q = "".join(ch for ch in q if unicodedata.category(ch)[0] != "C" or ch in "\n\t")
        q = " ".join(q.split())
        if not q or len(q) > prompts.MAX_QUESTION_CHARS:
            return _stop("error", ErrorCode.E_INPUT)
        return {"question": q}

    def _llm(
        self, state: AgentState, request: LlmRequest, schema: type[Any]
    ) -> tuple[LlmResult[Any] | None, LlmError | None, list[dict[str, Any]]]:
        calls = list(state.get("llm_calls", []))
        try:
            res = self.gateway.decide(request, schema)
        except LlmError as exc:
            calls.append(
                {
                    "purpose": request.purpose,
                    "provider": self.gateway.provider,
                    "model": self.gateway.model,
                    "error": str(exc.code),
                    "provider_request_id": exc.provider_request_id,
                }
            )
            return None, exc, calls
        calls.append(
            {
                "purpose": request.purpose,
                "provider": res.provider,
                "model": res.model,
                "attempts": res.attempts,
                "latency_ms": res.latency_ms,
                "input_tokens": res.usage.input_tokens,
                "output_tokens": res.usage.output_tokens,
                "cache_read_input_tokens": res.usage.cache_read_input_tokens,
                "cache_creation_input_tokens": res.usage.cache_creation_input_tokens,
                "provider_request_id": res.provider_request_id,
            }
        )
        return res, None, calls

    def n_extract_intent(self, state: AgentState) -> dict[str, Any]:
        try:
            window = self.dataset()
        except AgentError as exc:
            return _stop("error", exc.code)
        request = LlmRequest(
            purpose="intent",
            system_stable=prompts.intent_system(self.layer),
            system_dynamic=prompts.intent_context(window.window_start, window.data_end),
            user=prompts.wrap_question(state["question"]),
            effort="low",
        )
        res, err, calls = self._llm(state, request, IntentProposal)
        if err is not None:
            outcome: Outcome = "refused" if err.code is ErrorCode.E_LLM_REFUSAL else "error"
            return {**_stop(outcome, err.code), "llm_calls": calls}
        if res is None:  # unreachable: _llm returns a result or an error
            return {**_stop("error", ErrorCode.E_LLM_SCHEMA), "llm_calls": calls}
        if self.followups is not None:  # Phase 9D: the window bounds suggested periods
            return {"proposal": res.parsed, "llm_calls": calls, "window": window}
        return {"proposal": res.parsed, "llm_calls": calls}

    def n_resolve(self, state: AgentState) -> dict[str, Any]:
        r = resolve(state["proposal"], self.layer)
        if isinstance(r, Clarification):
            return _stop("clarification", ErrorCode.E_AMBIGUOUS, r.message)
        if isinstance(r, Refusal):
            out = _stop("refused", r.code, r.reason)
            return {**out, "refusal": dict(r.detail)} if r.detail else out
        return {"plan": r}

    def n_answer_definition(self, state: AgentState) -> dict[str, Any]:
        plan = state["plan"]
        card = self.layer.kpi_card(plan.kpi_id)
        bundle = EvidenceBundle(self.layer.catalog.synthetic_data_disclaimer)
        caveats = tuple(sorted({"synthetic_data", *(c["id"] for c in card["caveats"])}))
        for c in card["caveats"]:
            bundle.caveat_texts[c["id"]] = c["text"]
        draft = Draft(
            "The approved definition of this KPI is quoted below from the KPI catalog.",
            (),
                      caveats, bundle.disclaimer)  # fmt: skip
        check = verify(draft, bundle)
        answer = Answer(
            style=state["style"],
            direct_answer=draft.direct_answer,
            key_findings=(),
            evidence_table=(),
            definitions=(
                {
                    k: card[k]
                    for k in (
                        "id",
                        "name",
                        "business_meaning",
                        "formula",
                        "numerator",
                        "denominator",
                    )
                },
            ),
            context=(f"Time basis: {card['time_basis']['description']}",),
            limitations=(*card["limitations"], f"NULL versus zero: {card['null_vs_zero']}"),
            caveats=tuple({"id": c, "text": bundle.caveat_texts[c]} for c in caveats),
            disclaimer=bundle.disclaimer,
            verification=check,
        )
        if not check.ok:  # defensive: a definition answer must verify too
            return _stop("error", ErrorCode.E_ANALYSIS, "definition answer failed verification")
        return {"answer": answer, "outcome": "answered", "bundle": bundle}

    def n_execute(self, state: AgentState) -> dict[str, Any]:
        results: dict[str, TemplateResult] = {}
        for call in state["plan"].calls:
            if call.template_id not in self.layer.templates:  # defence in depth: registry only
                return _stop("error", ErrorCode.E_SECURITY, "template not in the approved registry")
            try:
                results[call.role] = self.runner(call.template_id, dict(call.params))
            except AgentError as exc:
                outcome: Outcome = "refused" if exc.code in REFUSAL_CODES else "error"
                return _stop(outcome, exc.code, exc.detail if outcome == "refused" else None)
        return {"results": results}

    def n_analyze(self, state: AgentState) -> dict[str, Any]:
        plan, results = state["plan"], state["results"]
        main = results["main"]
        if main.metadata["row_count"] == 0 or (
            "previous" in results and results["previous"].metadata["row_count"] == 0
        ):
            return _stop("no_data", ErrorCode.E_NO_DATA, _no_data_message(results))
        b = EvidenceBundle(self.layer.catalog.synthetic_data_disclaimer)
        try:
            if plan.intent == "kpi_value":
                ops.kpi_value(main, b)
            elif plan.intent == "compare_periods":
                cur, prev = ops.kpi_value(main, b), ops.kpi_value(results["previous"], b)
                b.findings.clear()
                ops.compare(cur, prev, b)
            elif plan.intent == "trend":
                ops.trend(main, b, plan.grain)
            elif plan.intent == "ranking":
                ops.rank(main, b, plan.n, plan.order)
            elif plan.intent == "contribution":
                total = _total(b, results.get("total_current"))
                measure = None if ops.COMPONENT_UNITS[plan.kpi_id][1] is None else "numerator"
                ops.contribution(main, b, measure, total)  # type: ignore[arg-type]
            elif plan.intent == "explain_change":
                t1, t0 = (
                    _total(b, results.get("total_current")),
                    _total(b, results.get("total_previous")),
                )
                explain_change(
                    main, results["previous"], b, current_total=t1, previous_total=t0, top=10
                )
        except AnalysisError as exc:
            return _stop("refused", exc.code, exc.detail)
        if not any(f.evidence_ids for f in b.findings):
            return _stop("no_data", ErrorCode.E_NO_DATA, _no_data_message(results))
        return {"bundle": b}

    def n_narrate(self, state: AgentState) -> dict[str, Any]:
        b = state["bundle"]
        ids = [i for f in b.findings for i in f.evidence_ids]
        evidence = [_evidence_for_prompt(b.items[i]) for i in dict.fromkeys(ids)]
        caveats = sorted(b.required_caveats(set(ids)))
        request = LlmRequest(
            purpose="narrate",
            system_stable=prompts.NARRATE_SYSTEM,
            system_dynamic="",
            user=prompts.narrate_user(
                state["question"], evidence, caveats, state.get("violations") or None
            ),
            effort="medium",
        )
        res, err, calls = self._llm(state, request, NarrativeDraft)
        narrations = state.get("narrations", 0) + 1
        if err is not None:  # deterministic answer; the reason is reported, not hidden
            return {
                "draft": None,
                "fallback_reason": str(err.code),
                "llm_calls": calls,
                "narrations": MAX_NARRATIONS,
            }
        if res is None:  # unreachable: _llm returns a result or an error
            return {"draft": None, "llm_calls": calls, "narrations": MAX_NARRATIONS}
        n: NarrativeDraft = res.parsed
        draft = Draft(n.direct_answer, tuple(n.findings), tuple(n.caveat_ids), b.disclaimer)
        return {"draft": draft, "llm_calls": calls, "narrations": narrations}

    def n_compose(self, state: AgentState) -> dict[str, Any]:
        b, draft = state["bundle"], state.get("draft")
        answer = compose(b, state["style"], draft)
        if draft is not None and answer.used_fallback:
            violations = list(answer.rejected_draft_violations)
            if state["narrations"] < MAX_NARRATIONS:
                return {"violations": violations}  # route back to narrate once with the violations
            return {
                "answer": answer,
                "outcome": "answered",
                "fallback_reason": "verification_failed",
                "violations": violations,
            }
        return {"answer": answer, "outcome": "answered"}

    def n_insights(self, state: AgentState) -> dict[str, Any]:
        """Phase 9B: judge the results already fetched; Phase 9D: suggest next questions.

        No query and no LLM. Never alters the answer, its evidence or its verification.
        """
        if state.get("outcome") != "answered" or "plan" not in state:
            return {}
        out: dict[str, Any] = {}
        report: InsightReport | None = None
        if self.insights is not None:
            try:
                report = self.insights.from_answer(state["plan"], state.get("results", {}))
            except (AgentError, ArithmeticError, ValueError) as exc:  # the answer stands without
                out["insights_error"] = type(exc).__name__
            if report is not None:
                out["insights"] = report
        if self.followups is not None and "proposal" in state:
            w = state.get("window")
            ctx = FollowUpContext(
                question=state["question"],
                proposal=state["proposal"],
                plan=state["plan"],
                window=window_of(w.window_start, w.data_end) if w is not None else None,
                answer_bundle=state.get("bundle"),
            )
            try:
                out["follow_ups"] = self.followups.generate(ctx, report)
            except (AgentError, ArithmeticError, ValueError) as exc:  # the answer stands without
                out["follow_ups_error"] = type(exc).__name__
        return out

    # ------------------------------------------------------------------ finish + audit
    def _finish(self, s: AgentState, raw_question: str) -> AgentResponse:
        outcome: Outcome = s.get("outcome", "error")
        answer = s.get("answer")
        code = s.get("code")
        message = s.get("message") or (answer.direct_answer if answer else _default_message(code))
        used_fallback = bool(answer and (answer.used_fallback or s.get("fallback_reason")))
        plan = s.get("plan")
        bundle = s.get("bundle")
        record = {
            "request_id": s["request_id"],
            "prompt_version": prompts.PROMPT_VERSION,
            "outcome": outcome,
            "code": code,
            "message": message if outcome != "answered" else None,
            **question_fingerprint(raw_question),
            "intent": s["proposal"].intent if "proposal" in s else None,
            "kpi": plan.kpi_id if plan else None,
            "breakdown": plan.breakdown if plan else None,
            "calls": [
                {"role": c.role, "template_id": c.template_id, "params": c.params}
                for c in plan.calls
            ]
            if plan
            else [],
            "rows": {k: r.metadata["row_count"] for k, r in s.get("results", {}).items()},
            "evidence_ids": sorted(bundle.items)[:500] if bundle else [],
            "verification": {
                "ok": answer.verification.ok if answer else None,
                "violations": [f"{v.code}: {v.message}" for v in answer.verification.violations]
                if answer
                else [],
                "rejected_draft": s.get("violations", []),
            },
            "used_fallback": used_fallback,
            "fallback_reason": s.get("fallback_reason"),
            **({"refusal": s["refusal"]} if s.get("refusal") else {}),
            "llm": s.get("llm_calls", []),
            "timings_ms": s.get("timings", {}),
        }
        if self.insights is not None:  # only when the optional Phase 9B node is enabled
            rep = s.get("insights")
            record["insights"] = {
                "rules_version": rep.rules_version if rep else None,
                "outcomes": [
                    {"rule": o.rule_id, "status": o.status,
                     "insight_id": o.insight.id if o.insight else None}
                    for o in rep.outcomes
                ] if rep else [],
                "error": s.get("insights_error"),
            }  # fmt: skip
        if self.followups is not None:  # only when the optional Phase 9D generator is enabled
            fu = s.get("follow_ups")
            record["follow_ups"] = {
                "current_plan_id": fu.current_plan_id if fu else None,
                "suggestions": [
                    {"id": x.id, "plan_id": x.plan_id, "category": x.category,
                     "source_kind": x.source_kind, "source_id": x.source_id}
                    for x in fu.suggestions
                ] if fu else [],
                "rejected": len(fu.rejected) if fu else 0,
                "resolve_calls": fu.resolve_calls if fu else 0,
                "error": s.get("follow_ups_error"),
            }  # fmt: skip
        if "origin" in s:  # e.g. a chosen follow-up; absent for ordinary questions
            record["origin"] = s["origin"]
        logged, audit_error = False, None
        if self.audit is not None:
            try:
                self.audit.write(record)
                logged = True
            except OSError as exc:  # reported on the response; never turns a failure into success
                audit_error = type(exc).__name__
        return AgentResponse(
            request_id=s["request_id"],
            outcome=outcome,
            message=message,
            answer=answer if outcome == "answered" else None,
            code=code,
            used_fallback=used_fallback,
            fallback_reason=s.get("fallback_reason"),
            audit_logged=logged,
            audit_error=audit_error,
            insights=s.get("insights") if outcome == "answered" else None,
            follow_ups=s.get("follow_ups") if outcome == "answered" else None,
        )


# ------------------------------------------------------------------ helpers
def _stop(outcome: Outcome, code: ErrorCode, message: str | None = None) -> dict[str, Any]:
    from mgip.agent.errors import USER_MESSAGES  # noqa: PLC0415 (tiny lookup, avoids a cycle)

    text = (
        message
        if message and outcome in ("clarification", "refused", "no_data")
        else USER_MESSAGES[code]
    )
    return {"outcome": outcome, "code": str(code), "message": text}


def _stop_or(nxt: str) -> Callable[[AgentState], str]:
    return lambda s: "end" if "outcome" in s else nxt


def _default_message(code: str | None) -> str:
    from mgip.agent.errors import USER_MESSAGES  # noqa: PLC0415

    return USER_MESSAGES[ErrorCode(code)] if code else "No answer was produced."


def _total(b: EvidenceBundle, result: TemplateResult | None) -> Evidence | None:
    if result is None:
        return None
    ev = ops.kpi_value(result, b)
    b.findings.pop()  # a supporting total, not a finding of its own
    return ev


def _no_data_message(results: dict[str, TemplateResult]) -> str:
    rows = [r for res in results.values() for r in res.records()]
    if any(r.get("is_suppressed") or (r.get("months_suppressed") or 0) > 0 for r in rows):
        return ("The matching values are suppressed (groups with fewer than 10 sessions) and "
                "cannot be "
                "shown; this is not a value of zero.")  # fmt: skip
    return (
        "No data matches this question (for example a filter value that does not exist); "
        "this is not a value of zero."
    )


def _evidence_for_prompt(ev: Evidence) -> dict[str, Any]:
    """What the narrator may know about an evidence item: no values, labels as inert data."""
    return {
        "id": ev.id,
        "metric": ev.metric_name,
        "operation": ev.operation,
        "unit": ev.unit,
        "period": ev.period.label if ev.period else None,
        "subject": safe_text(ev.subject_label) if ev.subject else None,
        "direction": ev.direction,
        "assessment": ev.assessment,
        "rank": ev.rank,
        "fields": [
            f
            for f, ok in (
                ("subject", bool(ev.subject)),
                ("period", ev.period is not None),
                ("rank", ev.rank is not None),
                ("metric", True),
            )
            if ok
        ],
    }
