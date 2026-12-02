"""Phase 9F suite: run every Phase 9 case offline, then the original 123-case regression twice
(Phase 9 features disabled, then enabled), and write machine-readable results.

    python -m mgip.eval phase9-check            dataset structure (no database)
    python -m mgip.eval phase9-ground-truth     oracle expectations (fixtures + FULL; no pipeline)
    python -m mgip.eval phase9 [--skip-regression] [--fixtures-only]

No language model, no API key, no network request; the fake gateway plays any model.
"""

from __future__ import annotations

import json
import tempfile
import time
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from mgip.agent.semantic.catalog import SemanticLayer, get_semantic_layer
from mgip.config.settings import PROJECT_ROOT
from mgip.eval import phase9 as p9
from mgip.eval.runner import jsonable, run_meta

TRUTH_NOTE = (
    "Expected results come from mgip.eval.phase9_oracle (independent re-implementation of the "
    "written definitions and fixed read-only evaluation queries) and from hand labels in the "
    "dataset; the two are cross-checked and the ground truth is refused if they disagree. No "
    "value here was produced by the code under test."
)


def _base() -> Any:
    from mgip.agent.audit import AuditLog  # noqa: PLC0415
    from mgip.agent.graph.runtime import build_analyst  # noqa: PLC0415 (opens the DB lazily)
    from mgip.agent.llm.fake import FakeGateway  # noqa: PLC0415

    tmp = Path(tempfile.mkdtemp(prefix="mgip_p9_"))
    return build_analyst(gateway=FakeGateway({}), audit=AuditLog(tmp / "unused.jsonl"))


def load_checked(layer: SemanticLayer) -> p9.P9Dataset:
    ds = p9.load()
    problems = p9.validate(ds, layer)
    if problems:
        raise SystemExit("phase 9 dataset problems:\n  " + "\n  ".join(problems))
    return ds


def cmd_check() -> int:
    layer = get_semantic_layer()
    ds = load_checked(layer)
    by: dict[str, int] = {}
    for c in ds.cases:
        by[c.category] = by.get(c.category, 0) + 1
    print(f"phase 9 dataset v{ds.version}: {len(ds.cases)} cases {by}; sha256 {ds.sha256[:16]}")
    return 0


def cmd_ground_truth() -> int:
    from mgip.db.engine import get_engine  # noqa: PLC0415

    layer = get_semantic_layer()
    ds = load_checked(layer)
    with get_engine("app").connect() as conn:
        cases, problems = p9.build_truth(ds, layer, conn)
    if problems:
        print(
            "ground truth NOT written; oracle and hand labels disagree:\n  " + "\n  ".join(problems)
        )
        return 1
    gt = {
        "dataset_sha256": ds.sha256,
        "created_utc": datetime.now(UTC).isoformat(timespec="seconds"),
        "method": TRUTH_NOTE,
        "synthetic_data": True,
        "cases": cases,
    }
    p9.GROUND_TRUTH.parent.mkdir(parents=True, exist_ok=True)
    p9.GROUND_TRUTH.write_text(json.dumps(jsonable(gt), indent=2, sort_keys=True), "utf-8")
    print(f"ground truth written: {p9.GROUND_TRUTH} ({len(cases)} cases)")
    return 0


# ---------------------------------------------------------------------------- regression
def regression(base: Any, out: Path) -> dict[str, Any]:
    """The original 123 cases (gold mode), disabled vs enabled, against the original truth."""
    from mgip.agent.intel.engine import InsightEngine  # noqa: PLC0415
    from mgip.agent.intel.followups import FollowUpGenerator  # noqa: PLC0415
    from mgip.eval.config import load_config  # noqa: PLC0415
    from mgip.eval.dataset import load_dataset, validate_dataset  # noqa: PLC0415
    from mgip.eval.runner import gold_gateway, run_cases  # noqa: PLC0415
    from mgip.eval.scoring import aggregate, score_case  # noqa: PLC0415

    cfg = load_config()
    layer = base.layer
    ds = load_dataset(cfg.path(cfg.dataset))
    if validate_dataset(ds, layer):
        raise SystemExit("the v1 dataset does not validate")
    truth = json.loads(cfg.path(cfg.ground_truth).read_text("utf-8"))
    if truth["dataset_sha256"] != ds.sha256:
        raise SystemExit("v1 ground truth does not match the v1 dataset")
    disclaimer = layer.catalog.synthetic_data_disclaimer
    modes = {
        "disabled": None,
        "enabled": {"insights": InsightEngine(layer), "followups": FollowUpGenerator(layer)},
    }
    runs: dict[str, Any] = {}
    for mode, features in modes.items():
        started = time.perf_counter()
        res = run_cases(
            list(ds.cases),
            base=base,
            gateway_for=gold_gateway,
            audit_path=out / f"regression-{mode}-audit.jsonl",
            pinned_model="fake-model",
            features=features,
        )
        scores = [
            score_case(c, o, layer, truth["cases"].get(c.id), disclaimer)
            for c, o in zip(ds.cases, res.observations, strict=True)
        ]
        runs[mode] = {
            "observations": res.observations,
            "scores": scores,
            "metrics": aggregate(scores),
            "seconds": round(time.perf_counter() - started, 1),
        }
    diffs: list[dict[str, Any]] = []
    for c, a, b in zip(
        ds.cases, runs["disabled"]["observations"], runs["enabled"]["observations"], strict=True
    ):
        fields = (
            "outcome",
            "code",
            "message",
            "evidence",
            "bundle",
            "direct_answer",
            "findings",
            "caveat_ids",
            "verified",
            "calls",
        )
        changed = [f for f in fields if getattr(a, f) != getattr(b, f)]
        if changed:
            diffs.append({"case": c.id, "fields": changed})
    vs_truth: dict[str, Any] = {}
    for mode, r in runs.items():
        sc = r["scores"]
        vs_truth[mode] = {
            "outcome_matches_truth": sum(
                o.outcome == truth["cases"][o.case_id]["outcome"] for o in r["observations"]
            ),
            "evidence_matches_truth": sum(
                o.evidence == truth["cases"][o.case_id]["evidence"]
                and o.bundle == truth["cases"][o.case_id]["bundle"]
                for o in r["observations"]
            ),
            "calls_match_truth": sum(
                o.calls == truth["cases"][o.case_id]["calls"] for o in r["observations"]
            ),
            "outcome_correct": r["metrics"]["intent_accuracy"]["outcome_correct_all"],
            "numbers_match_ground_truth": r["metrics"]["evidence_and_safety"][
                "numbers_match_ground_truth"
            ],
            "answers_verified": r["metrics"]["evidence_and_safety"]["answers_verified"],
            "cases": len(sc),
            "seconds": r["seconds"],
        }
    with (out / "regression_cases.jsonl").open("w", encoding="utf-8") as f:
        for mode, r in runs.items():
            for o in r["observations"]:
                f.write(
                    json.dumps(jsonable({"mode": mode, "observation": asdict(o)}), sort_keys=True)
                    + "\n"
                )
    return {
        "dataset_sha256": ds.sha256,
        "ground_truth_sha256": truth["dataset_sha256"],
        "by_mode": vs_truth,
        "disabled_vs_enabled_differences": diffs,
    }


# ---------------------------------------------------------------------------- run
def cmd_run(*, skip_regression: bool = False, fixtures_only: bool = False) -> int:
    layer = get_semantic_layer()
    ds = load_checked(layer)
    if not p9.GROUND_TRUTH.exists():
        raise SystemExit("no phase 9 ground truth; run: python -m mgip.eval phase9-ground-truth")
    truth = json.loads(p9.GROUND_TRUTH.read_text("utf-8"))
    if truth["dataset_sha256"] != ds.sha256:
        raise SystemExit("phase 9 ground truth was built from another dataset version; rebuild it")
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    out = PROJECT_ROOT / "eval" / "results" / f"phase9-offline-{stamp}"
    out.mkdir(parents=True, exist_ok=False)
    env = p9.Env(layer=layer, ds=ds, truth=truth, audit_dir=out)
    cases = [c for c in ds.cases if not fixtures_only or c.source != "full"]
    if not fixtures_only:
        env.base = _base()
        env.backend = env.fresh_backend()
    started = time.perf_counter()
    results: list[p9.CaseResult] = []
    for c in cases:
        if c.source in ("full", "code") and env.base is None:
            continue
        r = p9.run_case(c, env)
        results.append(r)
        print(
            f"{c.id} {c.kind:<17} {'PASS' if r.passed else 'FAIL'} {r.ms} ms"
            + (f"  {r.error}" if r.error else "")
        )
    suite_s = round(time.perf_counter() - started, 1)
    scored = p9.score(results)
    perf = performance(results, suite_s)
    sens = sensitivity(env)
    reg = None
    if not skip_regression and env.base is not None:
        reg = regression(env.base, out)
    meta = run_meta(
        "phase9-offline",
        ds.sha256,
        "none (fake gateway; no API call)",
        {
            "ground_truth": str(p9.GROUND_TRUTH.relative_to(PROJECT_ROOT)),
            "rules_config": "config/insight_rules.yaml (v2)",
            "fixtures_only": fixtures_only,
            "regression": reg is not None,
        },
    )
    (out / "run.json").write_text(json.dumps(meta, indent=2, default=str), "utf-8")
    with (out / "cases.jsonl").open("w", encoding="utf-8") as f:
        for r in results:
            f.write(json.dumps(jsonable(r.as_dict()), sort_keys=True) + "\n")
    payload = {"scores": scored, "performance": perf, "sensitivity": sens, "regression": reg}
    (out / "metrics.json").write_text(json.dumps(jsonable(payload), indent=2), "utf-8")
    (out / "report.md").write_text(render(meta, ds, results, scored, perf, reg, sens), "utf-8")
    print(f"results: {out}")
    print(json.dumps(scored["cases"]), json.dumps(scored["by_category"]))
    ok = scored["cases"]["harness_errors"] == 0
    return 0 if ok else 1


# deliberate threshold mutations; each must make at least one rule fixture fail
MUTATIONS: dict[str, tuple[tuple[str, ...], str]] = {
    "segment_rate.min_abs_change_pp 2.0 -> 1.0": (
        ("materiality", "segment_rate", "min_abs_change_pp"),
        "1.0",
    ),
    "rate.min_population 500 -> 300": (("materiality", "rate", "min_population"), "300"),
    "I01.min_ratio_change 0.05 -> 0.06": (("rules", "I01", "min_ratio_change"), "0.06"),
    "I03.min_share_change_pp 3.0 -> 3.5": (("rules", "I03", "min_share_change_pp"), "3.5"),
    "I06.min_share_of_change 0.50 -> 0.51": (("rules", "I06", "min_share_of_change"), "0.51"),
    "rate.min_abs_change_pp 1.0 -> 0.9": (("materiality", "rate", "min_abs_change_pp"), "0.9"),
}


def sensitivity(env: p9.Env) -> dict[str, Any]:
    """Re-run every rule fixture against a mutated threshold: the suite must notice each one."""
    from mgip.agent.intel.config import InsightConfig, default_insight_config  # noqa: PLC0415

    base = default_insight_config().model_dump(mode="json")
    out: dict[str, Any] = {}
    cases = [c for c in env.ds.cases if c.kind == "rule_fixture"]
    for name, (path, value) in MUTATIONS.items():
        raw = json.loads(json.dumps(base))
        node = raw
        for key in path[:-1]:
            node = node[key]
        node[path[-1]] = value
        env.rules_config = InsightConfig.model_validate(raw)
        try:
            failed = [c.id for c in cases if not p9.run_case(c, env).passed]
        finally:
            env.rules_config = None
        out[name] = {"detected_by": failed, "detected": bool(failed)}
    return out


def performance(results: list[p9.CaseResult], suite_s: float) -> dict[str, Any]:
    def by(kind: str) -> list[p9.CaseResult]:
        return [r for r in results if r.kind == kind]

    summ = [r.perf for r in by("summary_full") if "cold_ms" in r.perf]
    fus = [r.perf for r in results if r.kind.startswith("followup") and "elapsed_ms" in r.perf]
    diag = [r.perf for r in results if r.kind.startswith("diagnose")]
    ms = {k: sum(r.ms for r in by(k)) for k in sorted({r.kind for r in results})}
    return {
        "suite_seconds": suite_s,
        "ms_by_kind": ms,
        "summary": {"runs": summ},
        "follow_up_generation_ms": sorted(x["elapsed_ms"] for x in fus),
        "follow_up_resolve_calls": sorted(x["resolve_calls"] for x in fus),
        "diagnosis_template_calls": sorted(x.get("template_calls", 0) for x in diag),
        "rule_full_db_queries": [r.perf.get("db_queries") for r in by("rule_full")],
    }


def _rate(m: dict[str, Any]) -> str:
    ci = m.get("ci95")
    return (
        f"{m['k']}/{m['n']}"
        + (f" ({m['rate']:.1%})" if m["n"] else "")
        + (f" [Wilson 95% {ci[0]:.1%}-{ci[1]:.1%}]" if ci else "")
    )


def render(  # noqa: PLR0917 (report assembly)
    meta: dict[str, Any],
    ds: p9.P9Dataset,
    results: list[p9.CaseResult],
    scored: dict[str, Any],
    perf: dict[str, Any],
    reg: dict[str, Any] | None,
    sens: dict[str, Any] | None = None,
) -> str:
    out = [
        "# Phase 9F offline evaluation",
        "",
        f"Dataset `phase9_v1` sha256 `{ds.sha256[:16]}`; {len(ds.cases)} cases; run "
        f"{meta['created_utc']}. Synthetic data. No language model; nothing left the machine.",
        "",
        "Counts are of deterministic checks over hand-built fixtures and the FULL synthetic "
        "dataset. They are not samples of a population: the Wilson intervals describe only "
        "the spread of a proportion over these checks if they were exchangeable draws, and "
        "no statistical significance is claimed.",
        "",
        "## Cases by category",
        "",
        "| Category | Cases | Passed | Checks | Failed checks | Harness errors |",
        "|---|---|---|---|---|---|",
    ]
    for cat, v in scored["by_category"].items():
        out.append(
            f"| {cat} | {v['cases']} | {v['passed']} | {v['checks']} | "
            f"{v['checks_failed']} | {v['harness_errors']} |"
        )
    for group, ms in scored["metrics"].items():
        out += [
            "",
            f"## {group.replace('_', ' ').capitalize()}",
            "",
            "| Metric | Result |",
            "|---|---|",
        ]
        out += [f"| {m} | {_rate(v)} |" for m, v in ms.items()]
    det = scored["insight_detection"]
    out += [
        "",
        "## Insight detection (fired = positive)",
        "",
        "| Source | TP | FP | FN | TN | Precision | Recall |",
        "|---|---|---|---|---|---|---|",
    ]
    for src in ("fixture", "full", "all"):
        d = det[src]
        out.append(
            f"| {src} | {d['tp']} | {d['fp']} | {d['fn']} | {d['tn']} | {d['precision']} | "
            f"{d['recall']} |"
        )
    out += ["", "## Failed cases", ""]
    failed = [r for r in results if not r.passed]
    if not failed:
        out.append("None.")
    for r in failed:
        bad = [c for c in r.checks if not c.ok][:6]
        out.append(
            f"- **{r.case_id}** ({r.kind}): "
            + (r.error or "; ".join(f"{c.metric}: {c.detail}" for c in bad))
        )
    if sens:
        out += [
            "",
            "## Sensitivity (deliberately mutated thresholds)",
            "",
            "| Mutation | Detected | Failing fixtures |",
            "|---|---|---|",
        ]
        out += [
            f"| {k} | {'yes' if v['detected'] else 'NO'} | {', '.join(v['detected_by'])} |"
            for k, v in sens.items()
        ]
    out += ["", "## Performance", "", "```json", json.dumps(perf, indent=1, default=str), "```"]
    if reg is not None:
        out += [
            "",
            "## Original 123-case regression (gold mode)",
            "",
            "| Mode | Outcome = truth | Evidence = truth | Template calls = truth | Verified | "
            "Seconds |",
            "|---|---|---|---|---|---|",
        ]
        for mode, v in reg["by_mode"].items():
            out.append(
                f"| {mode} | {v['outcome_matches_truth']}/{v['cases']} | "
                f"{v['evidence_matches_truth']}/{v['cases']} | {v['calls_match_truth']}/"
                f"{v['cases']} | {_rate(v['answers_verified'])} | {v['seconds']} |"
            )
        d = reg["disabled_vs_enabled_differences"]
        out += [
            "",
            f"Disabled vs enabled: {len(d)} case(s) differ in outcome, evidence, answer "
            f"text, verification or template calls. {d if d else ''}",
        ]
    return "\n".join(out) + "\n"
