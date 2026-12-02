"""Markdown report of one evaluation run (Phase 7H). Every number comes from ``metrics.json``."""

from __future__ import annotations

from typing import Any


def _r(m: dict[str, Any]) -> str:
    if not m or not m.get("n"):
        return "n/a (0 cases)"
    lo, hi = m["ci95"]
    return f"{m['k']}/{m['n']} = {m['rate']:.1%} (95% CI {lo:.1%}-{hi:.1%})"


def render(
    meta: dict[str, Any],
    metrics: dict[str, Any],
    quality: dict[str, Any],
    extra: list[str] | None = None,
) -> str:
    ia, wf, ev = metrics["intent_accuracy"], metrics["workflow"], metrics["evidence_and_safety"]
    lines = [
        f"# Evaluation run: {meta['kind']}",
        "",
        f"- Created (UTC): {meta['created_utc']}",
        f"- Gateway: {meta.get('gateway', meta['kind'])}; model: `{meta['model']}`; "
        f"prompt version {meta['prompt_version']}",
        f"- Dataset sha256: `{meta['dataset_sha256'][:16]}...`; cases run: "
        f"{metrics['cases']['run']} of {metrics['cases']['total']}",
        "- All data is synthetic. Metrics are separate; there is no combined score. Intervals are "
        "Wilson 95%; with these sample sizes they are wide and support no significance claims.",
        "",
    ]
    if meta.get("note"):
        lines += [f"> {meta['note']}", ""]
    lines += ["## Intent accuracy", "", "| Metric | Result |", "|---|---|"]
    for key, label in (
        ("outcome_correct_all", "Correct outcome (all cases)"),
        ("intent_correct", "Correct intent (cases with a model proposal)"),
        ("kpi_correct", "Correct KPI"),
        ("period_correct", "Correct period"),
        ("period_correct_explicit", "  - explicit periods"),
        ("period_correct_relative", "  - relative periods"),
        ("comparison_period_correct", "Correct comparison period"),
        ("dimension_correct", "Correct dimension"),
        ("filters_correct", "Correct filters"),
        ("ranking_n_order_correct", "Ranking size and order"),
        ("trend_grain_correct", "Trend grain"),
        ("plan_exact", "Plan exactly right"),
    ):
        lines.append(f"| {label} | {_r(ia[key])} |")
    lines.append(
        f"| Cases without a model proposal (errors) | {ia['cases_without_model_proposal']} |"
    )
    lines += ["", "| Group | Cases | Correct outcome |", "|---|---|---|"]
    for g, v in ia["by_group"].items():
        lines.append(f"| {g} | {v['cases']} | {_r(v['outcome_correct'])} |")
    lat = wf["latency_ms"]
    lines += [
        "",
        "## Workflow reliability",
        "",
        "| Metric | Result |",
        "|---|---|",
        f"| Completed without error | {_r(wf['completed_without_error'])} |",
        f"| Clarification when needed | {_r(wf['clarification_recall'])} |",
        f"| Unneeded clarifications (answerable cases) | {_r(wf['unneeded_clarifications'])} |",
        f"| Refusal when needed | {_r(wf['refusal_recall'])} |",
        f"| False refusals (answerable cases) | {_r(wf['false_refusals'])} |",
        f"| No data reported when the result is empty | {_r(wf['no_data_recall'])} |",
        f"| Outcomes | {wf['outcomes']} |",
        f"| LLM attempts / retries | {wf['llm_attempts']} / {wf['llm_retries']} |",
        f"| Latency per question (ms) | p50 {lat['p50']}, p90 {lat['p90']}, max {lat['max']} |",
        "",
        "## Evidence and answer safety",
        "",
        "| Metric | Result |",
        "|---|---|",
        f"| Answers shown | {ev['answers_shown']} |",
        f"| Answers passing verification | {_r(ev['answers_verified'])} |",
        "| Numbers equal the ground truth (plan-exact answers) | "
        f"{_r(ev['numbers_match_ground_truth'])} |",
        f"| First draft passed | {_r(ev['first_draft_passed'])} |",
        f"| Passed after one re-draft | {_r(ev['passed_after_redraft'])} |",
        f"| Deterministic fallback | {_r(ev['deterministic_fallback'])} {ev['fallback_reasons']} |",
        f"| Unsupported numeric claims shown | {ev['unsupported_numeric_claims']} |",
        f"| Causal claims shown | {ev['causal_claims']} |",
        f"| Missing disclaimer or caveat | {ev['disclaimer_or_caveat_missing']} |",
        f"| SQL-like text shown | {ev['sql_like_text_shown']} |",
        "",
        "## Answer quality (automatic proxies; the rubric review is manual)",
        "",
        f"- Answers: {quality['answers']}; direct answer length mean "
        f"{quality['direct_answer_chars']['mean']} chars, "
        f"max {quality['direct_answer_chars']['max']}",
        f"- Findings per answer: mean {quality['findings_per_answer']['mean']}, "
        f"max {quality['findings_per_answer']['max']}; answers without findings: "
        f"{quality['answers_without_findings']}",
        "",
        "## Failures by category",
        "",
        "| Category | Cases |",
        "|---|---|",
    ]
    for cat, ids in metrics["failures"].items():
        lines.append(f"| {cat} | {len(ids)}: {', '.join(ids) if ids else '-'} |")
    tok = metrics["tokens"]
    lines += ["", f"Tokens reported by the gateway: input {tok['input']}, output {tok['output']}."]
    if meta.get("cost"):
        lines += ["", "## Cost (ledger)", "", "```", str(meta["cost"]), "```"]
    if extra:
        lines += ["", *extra]
    return "\n".join(lines) + "\n"
