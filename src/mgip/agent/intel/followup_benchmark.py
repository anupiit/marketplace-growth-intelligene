"""Offline measurement and examples of Phase 9D follow-up questions on the FULL dataset.

    python -m mgip.agent.intel.followup_benchmark [--out DIR] [--no-execute]

Every v1 evaluation case whose gold proposal resolves to a plan is answered through
``Backend.ask_guided`` (offline gateway; 7C templates as ``mgip_agent`` behind the 7B validator)
with insights and follow-ups enabled. The generator's cost is recorded (candidates, resolve()
calls, milliseconds). Then EVERY suggestion is executed through ``ask_guided`` exactly as the UI
does when one is chosen, to check that it runs its validated plan and ends answered (or no_data),
never refused or failed. A diagnosis-driven example uses the 9C diagnosis of a fired insight. No
language model is called; nothing leaves the machine. Timings describe this machine and the
synthetic dataset.
"""

from __future__ import annotations

import argparse
import json
import statistics
import time
from collections import Counter
from datetime import UTC, date, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any

from mgip.agent.graph.intent import Plan, resolve
from mgip.agent.graph.workflow import AgentResponse, Analyst
from mgip.agent.intel.engine import InsightEngine
from mgip.agent.intel.followups import (
    FollowUpConfig,
    FollowUpContext,
    FollowUpGenerator,
    FollowUpSet,
    window_of,
)
from mgip.agent.intel.model import PeriodPair
from mgip.agent.llm.schemas import IntentProposal, PeriodProposal
from mgip.config.settings import PROJECT_ROOT

if TYPE_CHECKING:  # the app layer is imported lazily: this is a command-line tool, not the engine
    from mgip.app.services.backend import AnalystBackend

DEFAULT_OUT = PROJECT_ROOT / "eval" / "results"
EXAMPLE_CASES = ("K01", "K28", "A01", "A21", "A23", "A30", "A31", "D01")
Q3 = PeriodPair.year_on_year(date(2025, 7, 1), date(2025, 9, 30))


def _backend(base: Analyst) -> AnalystBackend:
    from mgip.app.services.backend import AnalystBackend  # noqa: PLC0415

    enabled = Analyst(layer=base.layer, gateway=base.gateway, runner=base.runner,
                      dataset=base.dataset, audit=None, insights=InsightEngine(base.layer),
                      followups=FollowUpGenerator(base.layer))  # fmt: skip
    return AnalystBackend(enabled, live_gateway_factory=lambda: None)


def _fu_md(fs: FollowUpSet) -> list[str]:
    out = [f"- `{s.id}` [{s.category}; {s.source_kind}{f' {s.source_id}' if s.source_id else ''}]"
           f" **{s.question}** _{s.rationale}_ (plan `{s.plan_id}`: {', '.join(s.template_ids)})"
           for s in fs.suggestions]  # fmt: skip
    out += [f"- rejected ({r.code}): {r.question}: {r.reason}" for r in fs.rejected]
    return out or ["- (none)"]


def benchmark(base: Analyst, execute: bool = True) -> tuple[dict[str, Any], str]:
    from mgip.eval.config import load_config  # noqa: PLC0415
    from mgip.eval.dataset import load_dataset  # noqa: PLC0415

    cfg = load_config()
    ds = load_dataset(cfg.path(cfg.dataset))
    be = _backend(base)
    rows: list[dict[str, Any]] = []
    rejected: Counter[str] = Counter()
    categories: Counter[str] = Counter()
    executed: list[dict[str, Any]] = []
    md = ["# Phase 9D follow-up examples (FULL synthetic dataset)", "",
          "_Suggestions are questions, not findings. Each was validated into an approved plan; "
          "the executed answers below come from the unchanged guided pipeline._", ""]  # fmt: skip
    for case in ds.cases:
        p = case.expected.proposal
        if not isinstance(resolve(p, base.layer), Plan):
            continue
        started = time.perf_counter()
        resp = be.ask_guided(p)
        total_ms = (time.perf_counter() - started) * 1000
        fs = resp.follow_ups
        row: dict[str, Any] = {
            "case": case.id, "intent": p.intent, "kpi": p.kpi, "outcome": resp.outcome,
            "answer_ms": round(total_ms), "suggestions": 0, "candidates": 0,
            "resolve_calls": 0, "generation_ms": None,
        }  # fmt: skip
        if fs is not None:
            row.update(suggestions=len(fs.suggestions), candidates=fs.candidates,
                       resolve_calls=fs.resolve_calls, generation_ms=round(fs.elapsed_ms, 3),
                       categories=[s.category for s in fs.suggestions])  # fmt: skip
            rejected.update(r.code for r in fs.rejected)
            categories.update(s.category for s in fs.suggestions)
        rows.append(row)
        if case.id in EXAMPLE_CASES and fs is not None:
            md += [f"## {case.id}: {case.question}", "", f"Answer ({resp.outcome}): "
                   f"{resp.answer.direct_answer if resp.answer else resp.message}", ""]  # fmt: skip
            md += [*_fu_md(fs), ""]
        if execute and fs is not None:
            for s in fs.suggestions:
                executed.append(_execute(be, case.id, s, md if case.id in EXAMPLE_CASES else None))
    md += _diagnosis_example(base, be, executed if execute else None)
    exhaustive = _exhaustive(base, be, ds)
    gen = [r["generation_ms"] for r in rows if r["generation_ms"] is not None]
    outcomes = Counter(e["outcome"] for e in executed)
    result = {
        "generated_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "cases": len(rows),
        "answered": sum(r["outcome"] == "answered" for r in rows),
        "with_suggestions": sum(r["suggestions"] > 0 for r in rows),
        "suggestions": sum(r["suggestions"] for r in rows),
        "suggestions_per_answer": dict(sorted(Counter(r["suggestions"] for r in rows
                                                      if r["outcome"] == "answered").items())),
        "categories": dict(categories),
        "rejected": dict(rejected),
        "resolve_calls": {"total": sum(r["resolve_calls"] for r in rows),
                          "max": max((r["resolve_calls"] for r in rows), default=0)},
        "candidates_max": max((r["candidates"] for r in rows), default=0),
        "generation_ms": {"median": round(statistics.median(gen), 3) if gen else None,
                          "max": round(max(gen), 3) if gen else None},
        "worst_case": max(rows, key=lambda r: (r["resolve_calls"], r["candidates"])),
        "executed": {"total": len(executed), "outcomes": dict(outcomes),
                     "plan_matches": sum(e["plan_match"] for e in executed),
                     "verified": sum(e["verified"] for e in executed),
                     "median_ms": round(statistics.median([e["ms"] for e in executed]))
                     if executed else None,
                     "max_ms": max((e["ms"] for e in executed), default=None)},
        "exhaustive": exhaustive,
        "per_case": rows,
        "executions": executed,
        "synthetic": True,
    }  # fmt: skip
    return result, "\n".join(md)


def _execute(be: AnalystBackend, case: str, s: Any, md: list[str] | None) -> dict[str, Any]:
    started = time.perf_counter()
    nxt: AgentResponse = be.ask_guided(s.proposal, origin=f"follow_up:{s.id}")
    ms = round((time.perf_counter() - started) * 1000)
    match = nxt.follow_ups is not None and nxt.follow_ups.current_plan_id == s.plan_id
    verified = bool(nxt.answer and nxt.answer.verification.ok)
    if md is not None:
        text = nxt.answer.direct_answer if nxt.answer else nxt.message
        md += [f"  - executed `{s.id}` ({nxt.outcome}, {ms} ms): {text}"]
    return {"case": case, "id": s.id, "category": s.category, "outcome": nxt.outcome,
            "code": nxt.code, "plan_match": match, "verified": verified, "ms": ms}  # fmt: skip


def _diagnosis_example(
    base: Analyst, be: AnalystBackend, executed: list[dict[str, Any]] | None
) -> list[str]:
    report = InsightEngine(base.layer).run(Q3, be.run, ("I04",), diagnose=True)
    p = IntentProposal(
        intent="compare_periods", kpi="on_time_delivery_rate",
        period=PeriodProposal(start="2025-07-01", end="2025-09-30"),
        comparison_period=PeriodProposal(start="2024-07-01", end="2024-09-30"),
    )  # fmt: skip
    plan = resolve(p, base.layer)
    if not isinstance(plan, Plan):  # pragma: no cover (an approved combination)
        raise TypeError(plan)
    w = be.window()
    ctx = FollowUpContext("On-time delivery 2025-Q3 vs 2024-Q3", p, plan,
                          window_of(w.window_start, w.data_end))  # fmt: skip
    fs = FollowUpGenerator(base.layer).generate(ctx, report)
    md = ["## Insight- and diagnosis-driven (I04 with its 9C diagnosis, 2025-Q3 vs 2024-Q3)", "",
          f"Insights fired: {[i.rule_id for i in report.insights]}; diagnosis attached: "
          f"{[i.diagnosis is not None for i in report.insights]}", ""]  # fmt: skip
    md += [*_fu_md(fs), ""]
    if executed is not None:
        for s in fs.suggestions:
            executed.append(_execute(be, "I04-Q3", s, md))
    return [*md, ""]


def _exhaustive(base: Analyst, be: AnalystBackend, ds: Any) -> dict[str, Any]:
    """Resolve EVERY candidate (no slot limit) to show what validation accepts and rejects."""
    w = be.window()
    window = window_of(w.window_start, w.data_end)
    gen = FollowUpGenerator(base.layer, FollowUpConfig(max_suggestions=1000, max_resolutions=1000))
    codes: Counter[str] = Counter()
    examples: dict[str, list[str]] = {}
    candidates = valid = 0
    for case in ds.cases:
        p = case.expected.proposal
        plan = resolve(p, base.layer)
        if not isinstance(plan, Plan):
            continue
        fs = gen.generate(FollowUpContext(case.question, p, plan, window))
        candidates += fs.candidates
        valid += len(fs.suggestions)
        for r in fs.rejected:
            codes[r.code] += 1
            examples.setdefault(r.code, [])
            if len(examples[r.code]) < 3:  # noqa: PLR2004
                examples[r.code].append(f"{case.id}: {r.question} ({r.reason})")
    return {"candidates": candidates, "valid": valid, "rejected": dict(codes),
            "examples": examples}  # fmt: skip


def summary(result: dict[str, Any]) -> str:
    e = result["executed"]
    x = result["exhaustive"]
    lines = [
        "# Follow-up benchmark (synthetic data)", "",
        f"- cases with an executable gold plan: {result['cases']} "
        f"(answered: {result['answered']}); with at least one suggestion: "
        f"{result['with_suggestions']}; suggestions: {result['suggestions']}",
        f"- suggestions per answered case: {result['suggestions_per_answer']}",
        f"- categories: {result['categories']}",
        f"- rejected candidates by reason: {result['rejected']}",
        f"- resolve() calls: {result['resolve_calls']}; most candidates for one answer: "
        f"{result['candidates_max']}",
        f"- generation time (ms): {result['generation_ms']}",
        f"- worst case: {result['worst_case']}",
        f"- executed through ask_guided: {e['total']}; outcomes {e['outcomes']}; plan matches "
        f"{e['plan_matches']}; verified {e['verified']}; median {e['median_ms']} ms, "
        f"max {e['max_ms']} ms",
        f"- exhaustive validation (every candidate resolved, no slot limit, no answer evidence): "
        f"{x['candidates']} candidates, {x['valid']} valid, rejected {x['rejected']}",
        *[f"  - {code}: {ex}" for code, exs in x["examples"].items() for ex in exs],
    ]  # fmt: skip
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0] if __doc__ else None)
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--no-execute", action="store_true", help="do not execute the suggestions")
    args = ap.parse_args(argv)
    from mgip.agent.graph.runtime import build_analyst  # noqa: PLC0415
    from mgip.agent.llm.fake import FakeGateway  # noqa: PLC0415

    base = build_analyst(gateway=FakeGateway({}))  # the gateway is never called
    result, examples = benchmark(base, execute=not args.no_execute)
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    out = args.out / f"followups-benchmark-{stamp}"
    out.mkdir(parents=True, exist_ok=False)
    (out / "benchmark.json").write_text(json.dumps(result, indent=2, default=str), "utf-8")
    (out / "summary.md").write_text(summary(result), "utf-8")
    (out / "examples.md").write_text(examples, "utf-8")
    print(f"written {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
