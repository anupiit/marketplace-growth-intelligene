"""Command line of the Phase 7H evaluation.

    python -m mgip.eval check                    dataset and config checks (no database)
    python -m mgip.eval ground-truth             gold proposals through the approved pipeline
    python -m mgip.eval offline --mode gold      harness self-check (pipeline, not model)
    python -m mgip.eval offline --mode scripted  narration accounting + measured prompt sizes
    python -m mgip.eval offline --mode perturbed fault injection: every metric detects its error
    python -m mgip.eval project [--from DIR]     cost projection from a scripted run
    python -m mgip.eval preflight --stage B      live readiness checklist (no request, no client)
    python -m mgip.eval rehearsal --provider gemini  all cases via the real SDK + a mock transport
    python -m mgip.eval live --stage B --approve B   LOCKED: needs approved_stages in the config
    python -m mgip.eval phase9-check             Phase 9F dataset checks (no database)
    python -m mgip.eval phase9-ground-truth      Phase 9F oracle expectations (independent)
    python -m mgip.eval phase9 [--skip-regression] [--fixtures-only]   Phase 9F offline suite

Offline modes use the fake gateway: no API key, no network call to any model, no cost.
"""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from mgip.agent.audit import AuditLog
from mgip.agent.graph import prompts
from mgip.agent.llm.fake import FakeGateway
from mgip.agent.semantic.catalog import get_semantic_layer
from mgip.eval.config import DEFAULT_CONFIG, EvalConfig, load_config
from mgip.eval.cost import CostLedger
from mgip.eval.dataset import EvalCase, load_dataset, validate_dataset
from mgip.eval.preflight import preflight, summary
from mgip.eval.report import render
from mgip.eval.runner import (
    completed_cases,
    gold_gateway,
    ground_truth,
    jsonable,
    ledger_guard,
    perturbed_gateway_factory,
    project,
    run_cases,
    run_meta,
    scripted_gateway_factory,
)
from mgip.eval.scoring import Observation, aggregate, answer_quality, score_case

FAULT_DETECTION = {  # injected fault -> the field or category that must flag it
    "wrong_kpi": ("kpi_ok", False),
    "shifted_period": ("period_ok", False),
    "intent_timeout": ("failures", "llm_timeout_or_malformed"),
    "malformed": ("failures", "llm_timeout_or_malformed"),
    "rejected_drafts": ("failures", "deterministic_fallback"),
}


def _base_analyst() -> Any:
    from mgip.agent.graph.runtime import build_analyst  # noqa: PLC0415 (opens the DB lazily)

    tmp = Path(tempfile.mkdtemp(prefix="mgip_eval_"))
    return build_analyst(gateway=FakeGateway({}), audit=AuditLog(tmp / "unused.jsonl"))


def _load(cfg: EvalConfig) -> tuple[Any, Any]:
    layer = get_semantic_layer()
    ds = load_dataset(cfg.path(cfg.dataset))
    problems = validate_dataset(ds, layer)
    if problems:
        raise SystemExit("dataset problems:\n  " + "\n  ".join(problems))
    return layer, ds


def _truth(cfg: EvalConfig, ds: Any) -> dict[str, Any]:
    p = cfg.path(cfg.ground_truth)
    if not p.exists():
        raise SystemExit(f"no ground truth at {p}; run: python -m mgip.eval ground-truth")
    gt: dict[str, Any] = json.loads(p.read_text(encoding="utf-8"))
    if gt["dataset_sha256"] != ds.sha256:
        raise SystemExit("ground truth was built from another dataset version; rebuild it")
    return gt


def _run_dir(cfg: EvalConfig, label: str) -> Path:
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    d = cfg.path(cfg.results_dir) / f"{label}-{stamp}"
    d.mkdir(parents=True, exist_ok=False)
    return d


def _write_run(
    out: Path,
    *,
    meta: dict[str, Any],
    cases: list[EvalCase],
    observations: list[Observation],
    layer: Any,
    truth: dict[str, Any] | None,
    extra: list[str] | None = None,
) -> dict[str, Any]:
    disclaimer = layer.catalog.synthetic_data_disclaimer
    by_id = {c.id: c for c in cases}
    tcases = (truth or {}).get("cases", {})
    scores = [
        score_case(by_id[o.case_id], o, layer, tcases.get(o.case_id), disclaimer)
        for o in observations
    ]
    metrics = aggregate(scores)
    quality = answer_quality(observations)
    (out / "run.json").write_text(json.dumps(meta, indent=2, default=str), encoding="utf-8")
    with (out / "cases.jsonl").open("w", encoding="utf-8") as f:
        for o, s in zip(observations, scores, strict=True):
            row = {
                "question": by_id[o.case_id].question,
                "observation": asdict(o),
                "score": s.as_dict(),
            }
            f.write(json.dumps(jsonable(row), sort_keys=True) + "\n")
    (out / "metrics.json").write_text(
        json.dumps({"metrics": metrics, "answer_quality": quality}, indent=2, default=str),
        encoding="utf-8",
    )
    (out / "report.md").write_text(render(meta, metrics, quality, extra), encoding="utf-8")
    return {"metrics": metrics, "quality": quality, "scores": scores}


# ---------------------------------------------------------------------------- commands
def cmd_check(cfg: EvalConfig) -> int:
    _, ds = _load(cfg)
    if cfg.prompt_version != prompts.PROMPT_VERSION:
        print(
            f"prompt version mismatch: config {cfg.prompt_version}, code {prompts.PROMPT_VERSION}"
        )
        return 1
    _ = cfg.model_pricing
    ids = {c.id for c in ds.cases}
    for name, st in cfg.stages.items():
        if st.cases != "all" and not set(st.cases) <= ids:
            print(f"stage {name}: unknown case ids {sorted(set(st.cases) - ids)}")
            return 1
    groups: dict[str, int] = {}
    for c in ds.cases:
        groups[c.group] = groups.get(c.group, 0) + 1
    print(f"dataset v{ds.version}: {len(ds.cases)} cases {groups}; sha256 {ds.sha256[:16]}")
    approved = cfg.approved_stages or "none"
    print(f"config OK; pinned model {cfg.model}; live stages approved: {approved}")
    return 0


def cmd_preflight(cfg: EvalConfig, stage: str) -> int:
    """Readiness for a live stage, checked without any request, client or secret value."""
    from mgip.config.settings import get_settings  # noqa: PLC0415

    _, ds = _load(cfg)
    checks = preflight(cfg, get_settings(), ds.sha256, stage)
    for c in checks:
        print(f"  [{'ok' if c.ok else '--'}] {c.item:<18} {c.detail}")
    ready, owner, other = summary(checks)
    print(f"stage {stage} ready for a live run: {'yes' if ready else 'no'}")
    if owner:
        print(f"  needs the owner: {', '.join(owner)}")
    if other:
        print(f"  needs fixing: {', '.join(other)}")
    return 0 if not other else 1


def cmd_ground_truth(cfg: EvalConfig) -> int:
    _, ds = _load(cfg)
    cases = list(ds.cases)
    with tempfile.TemporaryDirectory() as tmp:
        res = run_cases(
            cases,
            base=_base_analyst(),
            gateway_for=gold_gateway,
            audit_path=Path(tmp) / "audit.jsonl",
            pinned_model="fake-model",
        )
    bad = []
    for c, o in zip(cases, res.observations, strict=True):
        if o.outcome != c.expected.outcome:
            bad.append(
                f"{c.id}: gold run gave {o.outcome} ({o.code}), expected {c.expected.outcome}"
            )
        if o.outcome == "answered" and not o.verified:
            bad.append(f"{c.id}: deterministic answer not verified")
    if bad:
        print("ground truth NOT written; label or pipeline problems:\n  " + "\n  ".join(bad))
        return 1
    window = _base_analyst().dataset()
    meta = run_meta(
        "ground_truth",
        ds.sha256,
        "none (gold proposals)",
        {"data_window": asdict(window), "source": "approved 7C/7D pipeline, mgip_agent"},
    )
    gt = ground_truth(res.observations, meta)
    p = cfg.path(cfg.ground_truth)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(jsonable(gt), indent=2, sort_keys=True), encoding="utf-8")
    outcomes: dict[str, int] = {}
    for o in res.observations:
        outcomes[o.outcome] = outcomes.get(o.outcome, 0) + 1
    print(f"ground truth written: {p} ({len(cases)} cases, outcomes {outcomes})")
    return 0


def cmd_offline(cfg: EvalConfig, mode: str) -> int:
    layer, ds = _load(cfg)
    truth = _truth(cfg, ds)
    cases = list(ds.cases)
    factory: Any = {
        "gold": gold_gateway,
        "scripted": scripted_gateway_factory(),
        "perturbed": perturbed_gateway_factory(layer),
    }[mode]
    out = _run_dir(cfg, f"offline-{mode}")
    res = run_cases(
        cases,
        base=_base_analyst(),
        gateway_for=factory,
        audit_path=out / "audit.jsonl",
        pinned_model="fake-model",
        overhead_tokens=cfg.estimation.request_overhead_tokens,
    )
    meta = run_meta(
        f"offline-{mode}",
        ds.sha256,
        "fake-model (offline; no API call)",
        {"gateway": "FakeGateway", "note": _NOTES[mode]},
    )
    extra: list[str] = []
    rc = 0
    written = _write_run(
        out, meta=meta, cases=cases, observations=res.observations, layer=layer, truth=truth
    )
    if mode == "perturbed":
        assigned = {k: v for k, v in factory.assigned.items() if v}
        scores = {s.case_id: s for s in written["scores"]}
        extra = ["## Fault detection", "", "| Case | Injected fault | Detected |", "|---|---|---|"]
        for cid, fault in sorted(assigned.items()):
            attr, want = FAULT_DETECTION[fault]
            got = getattr(scores[cid], attr)
            ok = (want in got) if attr == "failures" else (got is want)
            extra.append(f"| {cid} | {fault} | {'yes' if ok else 'NO'} |")
            rc |= 0 if ok else 1
        clean = [s for cid, s in scores.items() if cid not in assigned]
        false_alarms = [
            s.case_id for s in clean if s.failures and s.failures != ["deterministic_fallback"]
        ]
        extra += ["", f"Unperturbed cases with a failure flag: {false_alarms or 'none'}"]
        rc |= 1 if false_alarms else 0
        (out / "report.md").write_text(
            render(meta, written["metrics"], written["quality"], extra), encoding="utf-8"
        )
    if mode == "scripted":
        proj = project(
            cases,
            {o.case_id: o for o in res.observations},
            cfg.stages_dict(),
            pricing=cfg.model_pricing,
            budget=cfg.budget,
            estimation=cfg.estimation,
        )
        (out / "projection.json").write_text(json.dumps(proj, indent=2), encoding="utf-8")
        print(json.dumps(proj, indent=2))
    m = written["metrics"]
    print(f"results: {out}")
    print(
        json.dumps(
            {k: m[k] for k in ("cases", "workflow", "evidence_and_safety")}, indent=1, default=str
        )[:4000]
    )
    return rc


def cmd_rehearsal(cfg: EvalConfig, provider: str) -> int:
    """All cases through the REAL provider gateway and SDK, answered by a local mock transport."""
    from mgip.config.settings import get_settings  # noqa: PLC0415
    from mgip.eval.rehearsal import MockModel, factory, rehearsal_gateway  # noqa: PLC0415

    layer, ds = _load(cfg)
    truth = _truth(cfg, ds)
    cases = list(ds.cases)
    mock = MockModel(provider, cases)
    inner = rehearsal_gateway(provider, mock, get_settings())
    out = _run_dir(cfg, f"rehearsal-{provider}")
    ledger = None
    if inner.model in cfg.pricing:  # a throwaway ledger with the real stage-C limits
        ledger = CostLedger.open(out / "ledger.json", cfg.budget, cfg.pricing[inner.model], "C")
    res = run_cases(
        cases,
        base=_base_analyst(),
        gateway_for=factory(inner),
        audit_path=out / "audit.jsonl",
        pinned_model=inner.model,
        ledger=ledger,
        overhead_tokens=cfg.estimation.request_overhead_tokens,
        max_output_tokens=cfg.estimation.max_output_tokens_per_request,
    )
    meta = run_meta(
        f"rehearsal-{provider}",
        ds.sha256,
        f"{inner.model} (mock transport; no request left the machine)",
        {
            "gateway": inner.__class__.__name__,
            "note": "Real gateway and SDK; a mock HTTP transport plays a perfect model. Scores "
            "are 100% by construction; token usage is SIMULATED. Proves the plumbing only.",
            "http_requests": mock.requests,
            "by_purpose": mock.purposes,
            "cost": ledger.summary() if ledger else "no prices configured for this model",
            "stopped": res.stopped,
        },
    )
    written = _write_run(
        out, meta=meta, cases=cases, observations=res.observations, layer=layer, truth=truth
    )
    m = written["metrics"]
    print(f"results: {out}")
    print(f"http requests to the mock: {mock.requests} {mock.purposes}; stopped: {res.stopped}")
    ia, ev = m["intent_accuracy"], m["evidence_and_safety"]
    print(
        f"outcomes {ia['outcome_correct_all']['k']}/{ia['outcome_correct_all']['n']}; "
        f"plan exact {ia['plan_exact']['k']}/{ia['plan_exact']['n']}; "
        f"verified {ev['answers_verified']['k']}/{ev['answers_verified']['n']}; "
        f"first draft {ev['first_draft_passed']['k']}/{ev['first_draft_passed']['n']}; "
        f"numbers {ev['numbers_match_ground_truth']['k']}/{ev['numbers_match_ground_truth']['n']}"
    )
    if ledger:
        print(f"simulated cost: {json.dumps(ledger.summary()['overall'])}")
    ok = (
        res.stopped is None
        and ia["outcome_correct_all"]["k"] == ia["outcome_correct_all"]["n"]
        and ev["answers_verified"]["k"] == ev["answers_verified"]["n"]
    )
    return 0 if ok else 1


def cmd_project(cfg: EvalConfig, src: Path | None) -> int:
    _, ds = _load(cfg)
    if src is None:
        runs = sorted(cfg.path(cfg.results_dir).glob("offline-scripted-*"))
        if not runs:
            raise SystemExit("no scripted run; run: python -m mgip.eval offline --mode scripted")
        src = runs[-1]
    obs = {}
    for line in (src / "cases.jsonl").read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        o = row["observation"]
        obs[o["case_id"]] = Observation(**o)
    proj = project(
        list(ds.cases),
        obs,
        cfg.stages_dict(),
        pricing=cfg.model_pricing,
        budget=cfg.budget,
        estimation=cfg.estimation,
    )
    print(json.dumps(proj, indent=2))
    return 0


def cmd_live(  # pragma: no cover (locked; never run in Stage A)
    cfg: EvalConfig, stage: str, approve: str | None, resume: Path | None = None
) -> int:
    """Locked live stage. Never runs unless the owner listed the stage AND passed --approve."""
    if stage not in cfg.approved_stages or approve != stage:
        print(
            f"stage {stage} is not approved (config approved_stages={cfg.approved_stages}, "
            f"--approve={approve}). No request was sent."
        )
        return 2
    from mgip.agent.llm import get_gateway  # noqa: PLC0415
    from mgip.config.settings import get_settings  # noqa: PLC0415

    settings = get_settings()
    if settings.llm_provider != cfg.provider or settings.llm_model != cfg.model:
        print(f"configured model {settings.llm_model} != pinned {cfg.model}; refusing")
        return 2
    if cfg.prompt_version != prompts.PROMPT_VERSION:
        print("prompt version mismatch; refusing")
        return 2
    layer, ds = _load(cfg)
    ready, owner, other = summary(preflight(cfg, settings, ds.sha256, stage))
    if not ready:
        print(f"preflight failed (owner: {owner}, other: {other}); no request was sent")
        return 2
    truth = _truth(cfg, ds)
    st = cfg.stages[stage]
    cases = ds.select(None if st.cases == "all" else st.cases)
    ledger_guard(cfg.path(cfg.results_dir), cfg.path(cfg.ledger))
    ledger = CostLedger.open(cfg.path(cfg.ledger), cfg.budget, cfg.model_pricing, stage, lock=True)
    try:
        inner = get_gateway(settings)
        base = _base_analyst()
        first_rep = 1
        if resume is not None:  # skip what the stopped run finished; the ledger keeps its spend
            done = completed_cases(resume)
            cases = [c for c in cases if c.id not in done]
            first_rep = int(resume.name.split("-r")[1].split("-")[0])
        for rep in range(first_rep, st.repeats + 1):
            out = _run_dir(cfg, f"live-{stage}-r{rep}")
            res = run_cases(
                cases,
                base=base,
                gateway_for=lambda _c: inner,
                audit_path=out / "audit.jsonl",
                pinned_model=cfg.model,
                ledger=ledger,
                overhead_tokens=cfg.estimation.request_overhead_tokens,
                max_output_tokens=cfg.estimation.max_output_tokens_per_request,
                skip_purposes=frozenset({"narrate"}) if st.intent_only else frozenset(),
                progress=print,
            )
            meta = run_meta(
                f"live-{stage}-r{rep}",
                ds.sha256,
                cfg.model,
                {
                    "gateway": inner.__class__.__name__,
                    "cost": ledger.summary(),
                    "stopped": res.stopped,
                    "resumed_from": str(resume) if resume else None,
                },
            )
            _write_run(
                out, meta=meta, cases=cases, observations=res.observations, layer=layer, truth=truth
            )
            print(f"results: {out}")
            print(f"cost: {json.dumps(ledger.summary())}")
            if res.stopped:
                print(f"STOPPED: {res.stopped}")
                return 3
            cases = ds.select(None if st.cases == "all" else st.cases)  # next repeat: all cases
    finally:
        ledger.close()
    return 0


_NOTES = {
    "gold": "Harness self-check: the fake gateway returns the gold proposal, so interpretation "
    "metrics are 100% by construction. This validates the pipeline and the scorer, not a model.",
    "scripted": "Fake gateway with scripted narrations (good drafts; every 7th answerable case a "
    "rejected first draft; every 11th a narration timeout). Validates the verification accounting.",
    "perturbed": "Fault injection: deterministic wrong KPIs, shifted periods, timeouts, malformed "
    "outputs and rejected drafts. Shows that each metric detects its error. Not a model score.",
}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m mgip.eval")
    ap.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("check")
    sub.add_parser("ground-truth")
    rh = sub.add_parser("rehearsal")
    rh.add_argument("--provider", choices=["anthropic", "gemini"], required=True)
    pf = sub.add_parser("preflight")
    pf.add_argument("--stage", choices=["B", "C", "D"], default="B")
    off = sub.add_parser("offline")
    off.add_argument("--mode", choices=["gold", "scripted", "perturbed"], required=True)
    pr = sub.add_parser("project")
    pr.add_argument("--from", dest="src", type=Path)
    lv = sub.add_parser("live")
    lv.add_argument("--stage", choices=["B", "C", "D"], required=True)
    lv.add_argument("--approve")
    lv.add_argument("--resume", type=Path, help="a stopped live run directory to continue")
    sub.add_parser("phase9-check")
    sub.add_parser("phase9-ground-truth")
    p9 = sub.add_parser("phase9")
    p9.add_argument("--skip-regression", action="store_true")
    p9.add_argument("--fixtures-only", action="store_true", help="no database: fixture cases only")
    a = ap.parse_args(argv)
    if a.cmd.startswith("phase9"):  # Phase 9F: its own dataset and ground truth (offline)
        from mgip.eval import phase9_suite  # noqa: PLC0415

        if a.cmd == "phase9-check":
            return phase9_suite.cmd_check()
        if a.cmd == "phase9-ground-truth":
            return phase9_suite.cmd_ground_truth()
        return phase9_suite.cmd_run(skip_regression=a.skip_regression,
                                    fixtures_only=a.fixtures_only)  # fmt: skip
    cfg = load_config(a.config)
    commands: dict[str, Any] = {
        "check": lambda: cmd_check(cfg),
        "ground-truth": lambda: cmd_ground_truth(cfg),
        "preflight": lambda: cmd_preflight(cfg, a.stage),
        "rehearsal": lambda: cmd_rehearsal(cfg, a.provider),
        "offline": lambda: cmd_offline(cfg, a.mode),
        "project": lambda: cmd_project(cfg, a.src),
        "live": lambda: cmd_live(cfg, a.stage, a.approve, a.resume),
    }
    rc: int = commands[a.cmd]()
    return rc


if __name__ == "__main__":
    sys.exit(main())
