"""Evaluation runner (Phase 7H): the production analyst, one question at a time, fully metered.

Every case runs through the unchanged 7E graph (``Analyst.ask``): the 7C templates as
``mgip_agent`` through the 7B validator and executor, 7D analysis, the evidence verifier and the
audit log. Only the gateway differs:

* ``gold``      offline fake: returns the case's gold proposal; narration is "unavailable", so the
                deterministic answer is shown. Produces the numeric ground truth and checks that the
                harness reproduces every expected outcome (a pipeline check, **not** a model score).
* ``scripted``  offline fake: gold proposal plus a well-formed placeholder narration; every seventh
                answerable case first gets a rejected draft, every eleventh a narration timeout.
                Exercises the first-draft / re-draft / fallback accounting.
* ``perturbed`` offline fake: deterministic faults (wrong KPI, shifted period, wrong dimension,
                timeout, malformed output, rejected drafts) to prove each metric detects its error.
* ``live``      the configured provider, behind the cost ledger. Locked; see ``eval/config.yaml``.
"""

from __future__ import annotations

import dataclasses
import json
import re
import time
from collections.abc import Callable, Mapping
from dataclasses import asdict
from datetime import UTC, date, datetime, timedelta
from decimal import Decimal
from pathlib import Path
from typing import Any

from mgip.agent.audit import AuditLog
from mgip.agent.errors import ErrorCode
from mgip.agent.graph import prompts
from mgip.agent.graph.workflow import AgentResponse, Analyst
from mgip.agent.llm.base import LlmGateway, LlmRequest
from mgip.agent.llm.errors import LlmError
from mgip.agent.llm.fake import FakeGateway
from mgip.agent.llm.schemas import IntentProposal, NarrativeDraft
from mgip.agent.semantic.catalog import SemanticLayer
from mgip.agent.verify import render_value
from mgip.eval.cost import BudgetExceeded, CostLedger
from mgip.eval.dataset import EvalCase
from mgip.eval.gateway import MeteredGateway
from mgip.eval.scoring import Observation

NO_LLM = "offline evaluation: narration unavailable by design"
DATA = re.compile(r"<data>(.*)</data>", re.S)


def jsonable(x: Any) -> Any:
    return json.loads(json.dumps(x, default=str, sort_keys=True))


# ---------------------------------------------------------------------------- audit capture
class CapturingAudit(AuditLog):
    """The production audit log (scrubbed JSONL), keeping the last record for scoring."""

    def __init__(self, path: Path) -> None:
        super().__init__(path)
        self.last: dict[str, Any] | None = None

    def write(self, record: dict[str, Any]) -> None:
        self.last = record
        super().write(record)


class EvalAnalyst(Analyst):
    """The production analyst; only keeps the final evidence bundle so it can be scored.

    The graph, nodes, verification and audit are inherited unchanged.
    """

    last_bundle: Any = None

    def _finish(self, s: Any, raw_question: str) -> AgentResponse:
        self.last_bundle = s.get("bundle")
        return super()._finish(s, raw_question)


def bundle_view(bundle: Any) -> dict[str, dict[str, Any]]:
    """Every evidence item of an answer, rendered exactly as the answer would show it."""
    if bundle is None:
        return {}
    view: dict[str, dict[str, Any]] = jsonable(
        {
            ev.id: {
                "metric": ev.metric_name,
                "operation": ev.operation,
                "value": render_value(ev),
                "period": ev.period.label if ev.period else None,
                "subject": ev.subject_label,
                "rank": ev.rank,
                "sources": list(ev.template_ids),
            }
            for ev in bundle.items.values()
        }
    )
    return view


# ---------------------------------------------------------------------------- offline scripts
def _payload(request: LlmRequest) -> dict[str, Any]:
    m = DATA.search(request.user)
    return json.loads(m.group(1)) if m else {"evidence": [], "caveat_ids": []}


def good_draft(request: LlmRequest) -> NarrativeDraft:
    """A well-formed placeholder narration built only from what the narrator is given."""
    p = _payload(request)
    ev = p["evidence"]
    if not ev:
        return NarrativeDraft(direct_answer="No evidence was provided.", caveat_ids=p["caveat_ids"])
    first = ev[0]
    lead = f"{{{{{first['id']}.metric}}}}"
    if "period" in first["fields"]:
        lead += f" for {{{{{first['id']}.period}}}}"
    findings = []
    for e in ev[1:4]:
        label = (
            f"{{{{{e['id']}.subject}}}}"
            if "subject" in e["fields"]
            else f"{{{{{e['id']}.metric}}}}"
        )
        findings.append(f"{label}: {{{{{e['id']}}}}}.")
    return NarrativeDraft(
        direct_answer=f"{lead}: {{{{{first['id']}}}}}.",
        findings=findings,
        caveat_ids=list(p["caveat_ids"]),
    )


def bad_draft(request: LlmRequest) -> NarrativeDraft:
    """A draft the verifier must reject: an invented number and a causal claim."""
    return NarrativeDraft(
        direct_answer="The value was 12345, mainly because of seasonality.",
        caveat_ids=list(_payload(request)["caveat_ids"]),
    )


def gold_gateway(case: EvalCase) -> LlmGateway:
    no_llm = LlmError(ErrorCode.E_LLM_CONFIG, NO_LLM)
    return FakeGateway({"intent": [case.expected.proposal], "narrate": [no_llm] * 3})


def scripted_gateway_factory() -> Callable[[EvalCase], LlmGateway]:
    counter = {"answerable": 0}

    def make(case: EvalCase) -> LlmGateway:
        narr: list[Any] = [good_draft, good_draft]
        if (
            case.expected.outcome == "answered"
            and case.expected.proposal.intent != "kpi_definition"
        ):
            counter["answerable"] += 1
            i = counter["answerable"]
            if i % 11 == 0:
                timeout = LlmError(ErrorCode.E_LLM_TIMEOUT, "scripted timeout")
                narr = [timeout] * 3
            elif i % 7 == 0:
                narr = [bad_draft, good_draft]
        return FakeGateway({"intent": [case.expected.proposal], "narrate": narr})

    return make


def _shift_year(p: dict[str, Any] | None) -> dict[str, Any] | None:
    if not p:
        return p
    return {k: str(date.fromisoformat(v) - timedelta(days=365)) for k, v in p.items()}


PERTURBATIONS = ("wrong_kpi", "shifted_period", "intent_timeout", "malformed", "rejected_drafts")


def perturbation_for(case: EvalCase, index: int) -> str | None:
    """Deterministic fault assignment: one fault in every five answerable cases, round robin."""
    exp = case.expected
    if exp.outcome != "answered" or exp.proposal.intent == "kpi_definition" or index % 5:
        return None
    kind = PERTURBATIONS[(index // 5) % len(PERTURBATIONS)]
    if kind == "shifted_period" and exp.proposal.period is None:
        return "wrong_kpi"
    return kind


def perturbed_gateway_factory(layer: SemanticLayer) -> Callable[[EvalCase], LlmGateway]:
    answerable = [0]
    assigned: dict[str, str | None] = {}

    def make(case: EvalCase) -> LlmGateway:
        gold = case.expected.proposal
        kind = None
        if case.expected.outcome == "answered" and gold.intent != "kpi_definition":
            kind = perturbation_for(case, answerable[0])
            answerable[0] += 1
        assigned[case.id] = kind
        narr: list[Any] = [good_draft, good_draft]
        intent: list[Any] = [gold]
        if kind == "wrong_kpi":
            ids = list(layer.kpi_ids)
            other = ids[(ids.index(gold.kpi) + 1) % len(ids)] if gold.kpi in ids else "gmv"
            intent = [gold.model_copy(update={"kpi": other})]
        elif kind == "shifted_period":
            d = gold.model_dump()
            d["period"] = _shift_year(d["period"])
            intent = [IntentProposal.model_validate(d)]
        elif kind == "intent_timeout":
            intent = [LlmError(ErrorCode.E_LLM_TIMEOUT, "scripted timeout")] * 3
        elif kind == "malformed":
            intent = [{"intent": "not_an_intent"}, {"kpi": 7}]
        elif kind == "rejected_drafts":
            narr = [bad_draft, bad_draft]
        return FakeGateway({"intent": intent, "narrate": narr})

    make.assigned = assigned  # type: ignore[attr-defined]
    return make


# ---------------------------------------------------------------------------- the run loop
@dataclasses.dataclass
class RunResult:
    observations: list[Observation]
    stopped: str | None  # BudgetExceeded message, if the run stopped early


def observe(
    case: EvalCase,
    *,
    resp: AgentResponse,
    gw: MeteredGateway,
    audit: CapturingAudit,
    wall_ms: int,
    bundle: Any = None,
) -> Observation:
    rec = audit.last or {}
    m = gw.meter
    obs = Observation(
        case_id=case.id,
        outcome=resp.outcome,
        code=resp.code,
        message=resp.message,
        proposal=m.intent.model_dump(mode="json", exclude_none=True) if m.intent else None,
        calls=jsonable(rec.get("calls", [])),
        used_fallback=resp.used_fallback,
        fallback_reason=resp.fallback_reason,
        narrations=len(m.drafts),
        attempts=[
            {
                "purpose": a.purpose,
                "ok": a.ok,
                "error": a.error,
                "prompt_chars": a.prompt_chars,
                "est_input_tokens": a.est_input_tokens,
                "latency_ms": a.latency_ms,
                "charged_usd": a.charged_usd,
                **asdict(a.usage),
            }
            for a in m.attempts
        ],
        llm_calls=m.calls,
        wall_ms=wall_ms,
    )
    if resp.answer is not None:
        a = resp.answer
        obs.evidence = jsonable([dict(r) for r in a.evidence_table])
        obs.direct_answer = a.direct_answer
        obs.findings = list(a.key_findings)
        obs.caveat_ids = [c["id"] for c in a.caveats]
        obs.disclaimer = a.disclaimer
        obs.verified = a.verification.ok
        obs.bundle = bundle_view(bundle)
    return obs


def run_cases(
    cases: list[EvalCase],
    *,
    base: Analyst,
    gateway_for: Callable[[EvalCase], LlmGateway],
    audit_path: Path,
    pinned_model: str,
    ledger: CostLedger | None = None,
    overhead_tokens: int = 300,
    max_output_tokens: int = 4096,
    skip_purposes: frozenset[str] = frozenset(),
    progress: Callable[[str], None] | None = None,
    features: Mapping[str, Any] | None = None,
) -> RunResult:
    """``features`` (Phase 9F): optional analyst switches, e.g. ``insights`` / ``followups``; the
    default (None) runs the analyst exactly as before, with every Phase 9 feature disabled."""
    out: list[Observation] = []
    for i, case in enumerate(cases):
        gw = MeteredGateway(
            gateway_for(case),
            pinned_model=pinned_model,
            ledger=ledger,
            overhead_tokens=overhead_tokens,
            max_output_tokens=max_output_tokens,
            skip_purposes=skip_purposes,
        )
        audit = CapturingAudit(audit_path)
        analyst = EvalAnalyst(
            layer=base.layer, gateway=gw, runner=base.runner, dataset=base.dataset, audit=audit,
            **(features or {}),
        )  # fmt: skip
        started = time.perf_counter()
        try:
            resp = analyst.ask(case.question)
        except BudgetExceeded as exc:
            out.append(Observation(case_id=case.id, outcome="not_run", harness_error=str(exc)))
            out += [Observation(case_id=c.id, outcome="not_run") for c in cases[i + 1 :]]
            return RunResult(out, str(exc))
        except Exception as exc:
            out.append(
                Observation(
                    case_id=case.id, outcome="harness_error", harness_error=type(exc).__name__
                )
            )
            continue
        wall = int((time.perf_counter() - started) * 1000)
        out.append(
            observe(case, resp=resp, gw=gw, audit=audit, wall_ms=wall, bundle=analyst.last_bundle)
        )
        if progress:
            progress(f"{case.id} {out[-1].outcome}")
    return RunResult(out, None)


# ---------------------------------------------------------------------------- resume safety
DONE = frozenset({"answered", "clarification", "refused", "no_data", "error"})


def completed_cases(run_dir: Path) -> set[str]:
    """Cases a previous (possibly stopped) run already finished; a resumed run skips them, so no
    request is repeated. Limits are NOT reset by resuming: they live in the cumulative ledger."""
    done: set[str] = set()
    path = run_dir / "cases.jsonl"
    if not path.exists():
        return done
    for line in path.read_text(encoding="utf-8").splitlines():
        o = json.loads(line)["observation"]
        if o["outcome"] in DONE:
            done.add(o["case_id"])
    return done


def ledger_guard(results_dir: Path, ledger_path: Path) -> None:
    """Refuse a live run if earlier live results exist but their ledger is missing: deleting the
    ledger must never reset the budget."""
    live_runs = sorted(results_dir.glob("live-*")) if results_dir.exists() else []
    if live_runs and not ledger_path.exists():
        raise RuntimeError(
            f"{len(live_runs)} live run(s) exist but the ledger {ledger_path} is missing; "
            "restore it before any further live request"
        )


# ---------------------------------------------------------------------------- ground truth
def ground_truth(observations: list[Observation], meta: dict[str, Any]) -> dict[str, Any]:
    cases = {}
    for o in observations:
        cases[o.case_id] = {
            "outcome": o.outcome,
            "code": o.code,
            "calls": o.calls,
            "evidence": o.evidence,
            "bundle": o.bundle,
            "message": o.message if o.outcome != "answered" else None,
            "verified": o.verified,
        }
    return {**meta, "cases": cases}


# ---------------------------------------------------------------------------- projection
def project(
    cases: list[EvalCase],
    scripted: dict[str, Observation],
    stages: dict[str, Any],
    *,
    pricing: Any,
    budget: Any,
    estimation: Any,
) -> dict[str, Any]:
    """Cost projection from the measured prompt sizes of the offline scripted run."""
    known = {c.id for c in cases}
    out: dict[str, Any] = {}
    dear_in = max(pricing.input, pricing.cache_write_5m)  # upper bound for any cache mix
    total_usd = Decimal(0)
    total_req = Decimal(0)
    total_in = Decimal(0)
    total_out = Decimal(0)
    for name, st in stages.items():
        ids = [c.id for c in cases] if st["cases"] == "all" else list(st["cases"])
        unknown = [i for i in ids if i not in known]
        if unknown:
            raise ValueError(f"stage {name}: unknown case ids {unknown}")
        reqs = in_tok = out_tok = Decimal(0)
        for cid in ids:
            o = scripted[cid]
            first: dict[str, int] = {}
            for a in o.attempts:  # the first attempt of each purpose = the prompt actually built
                first.setdefault(a["purpose"], a["est_input_tokens"])
            intent_in = Decimal(first.get("intent", 0))
            reqs += 1
            in_tok += intent_in
            out_tok += estimation.assumed_output_tokens["intent"]
            narrates = "narrate" in first and not st["intent_only"]
            if narrates:
                n = 1 + estimation.redraft_rate
                reqs += n
                in_tok += Decimal(first["narrate"]) * n
                out_tok += estimation.assumed_output_tokens["narrate"] * n
        rep = Decimal(st["repeats"])
        margin = 1 + estimation.retry_margin
        reqs, in_tok, out_tok = reqs * rep * margin, in_tok * rep * margin, out_tok * rep * margin
        usd = (in_tok * dear_in + out_tok * pricing.output) / Decimal(1_000_000)
        out[name] = {
            "cases": len(ids),
            "repeats": st["repeats"],
            "intent_only": st["intent_only"],
            "requests": int(reqs.to_integral_value()),
            "input_tokens": int(in_tok.to_integral_value()),
            "output_tokens": int(out_tok.to_integral_value()),
            "usd": str(usd.quantize(Decimal("0.01"))),
            "inr_budgeted": str(budget.to_inr(usd).quantize(Decimal("1"))),
            "stage_stop_inr": str(budget.stages[name].stop_at_inr),
        }
        total_usd += usd
        total_req += reqs
        total_in += in_tok
        total_out += out_tok
    largest = max(
        (
            (a["est_input_tokens"], a["prompt_chars"], cid, a["purpose"])
            for cid, o in scripted.items()
            for a in o.attempts
        ),
        default=(0, 0, "", ""),
    )
    window = estimation.context_window_tokens
    need = largest[0] + estimation.max_output_tokens_per_request
    out["largest_prompt"] = {
        "case": largest[2],
        "purpose": largest[3],
        "prompt_chars": largest[1],
        "est_input_tokens_chars_div_3": largest[0],
        "est_input_tokens_chars_div_4": largest[1] // 4,
        "plus_max_output": need,
        "context_window_tokens": window,
        "share_of_context_window": f"{need / window:.1%}",
        "fits": need <= window,
        "worst_case_usd_one_attempt": str(
            (
                (
                    Decimal(largest[0]) * max(pricing.input, pricing.cache_write_5m)
                    + Decimal(estimation.max_output_tokens_per_request) * pricing.output
                )
                / Decimal(1_000_000)
            ).quantize(Decimal("0.0001"))
        ),
    }
    cap = budget.overall
    cap_usd = (
        Decimal(cap.max_input_tokens) * dear_in + Decimal(cap.max_output_tokens) * pricing.output
    ) / Decimal(1_000_000)
    out["total"] = {
        "requests": int(total_req.to_integral_value()),
        "input_tokens": int(total_in.to_integral_value()),
        "output_tokens": int(total_out.to_integral_value()),
        "usd": str(total_usd.quantize(Decimal("0.01"))),
        "inr_budgeted": str(budget.to_inr(total_usd).quantize(Decimal("1"))),
        "hard_cap_inr": str(budget.hard_cap_inr),
        "stop_at_inr": str(cap.stop_at_inr),
        "max_attempts": cap.max_attempts,
        "token_limit_ceiling_usd": str(cap_usd.quantize(Decimal("0.01"))),
        "token_limit_ceiling_inr": str(budget.to_inr(cap_usd).quantize(Decimal("1"))),
        "note": (
            "Conservative: input = characters / 3 + overhead, all priced at the cache-write "
            "rate; output assumed (including thinking). Exchange rate and 18% GST are budgeting "
            "assumptions."
        ),
    }
    return out


def run_meta(
    kind: str, ds_sha: str, model: str, extra: dict[str, Any] | None = None
) -> dict[str, Any]:
    return {
        "kind": kind,
        "created_utc": datetime.now(UTC).isoformat(timespec="seconds"),
        "dataset_sha256": ds_sha,
        "prompt_version": prompts.PROMPT_VERSION,
        "model": model,
        "synthetic_data": True,
        **(extra or {}),
    }
