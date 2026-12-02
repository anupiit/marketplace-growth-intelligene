"""Offline performance measurement and examples of Phase 9C diagnostics on the FULL dataset.

    python -m mgip.agent.intel.benchmark [--out DIR]

For every supported KPI and two period pairs (2025 vs 2024, 2025-Q3 vs 2024-Q3) it runs a
diagnosis on a COLD cache (every template call reaches the production runner: 7C templates as
``mgip_agent`` behind the 7B validator) and again on a WARM cache, then the insight engine with
``diagnose=True`` on one shared cache. No language model is called; nothing leaves the machine.
Timings describe this machine and the synthetic dataset, not a production system.
"""

from __future__ import annotations

import argparse
import json
import time
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any

from mgip.agent.intel.config import default_insight_config
from mgip.agent.intel.diagnose import SUPPORTED_KPIS, Diagnoser
from mgip.agent.intel.engine import InsightEngine
from mgip.agent.intel.execution import CachedRunner, Runner
from mgip.agent.intel.model import PeriodPair
from mgip.config.settings import PROJECT_ROOT

DEFAULT_OUT = PROJECT_ROOT / "eval" / "results"
PAIRS = {
    "2025 vs 2024": PeriodPair.year_on_year(date(2025, 1, 1), date(2025, 12, 31)),
    "2025-Q3 vs 2024-Q3": PeriodPair.year_on_year(date(2025, 7, 1), date(2025, 9, 30)),
}
EXAMPLES = (
    ("on_time_delivery_rate", "2025-Q3 vs 2024-Q3"),
    ("gmv", "2025-Q3 vs 2024-Q3"),
    ("session_conversion_rate", "2025 vs 2024"),
    ("take_rate", "2025 vs 2024"),
)


def benchmark(layer: Any, runner: Runner) -> tuple[dict[str, Any], str]:
    cfg = default_insight_config()
    diagnoser = Diagnoser(layer, cfg)
    rows: list[dict[str, Any]] = []
    md = ["# Phase 9C diagnostic examples (FULL synthetic dataset, rules version "
          f"{cfg.version})", ""]  # fmt: skip
    for label, pair in PAIRS.items():
        warm = CachedRunner(runner, layer.templates)
        for kpi in SUPPORTED_KPIS:
            cold = CachedRunner(runner, layer.templates)
            started = time.perf_counter()
            r = diagnoser.diagnose(kpi, pair, cold, require_material=False)
            cold_ms = (time.perf_counter() - started) * 1000
            diagnoser.diagnose(kpi, pair, warm, require_material=False)  # fill
            started = time.perf_counter()
            again = diagnoser.diagnose(kpi, pair, warm, require_material=False)
            warm_ms = (time.perf_counter() - started) * 1000
            gated = diagnoser.diagnose(kpi, pair, CachedRunner(runner, layer.templates))
            rows.append({
                "pair": label, "kpi": kpi, "status": r.status, "material": r.material,
                "dimensions_examined": sum(d.status not in ("not_examined",) and d.calls > 0
                                           for d in r.dimensions),
                "dimensions_decomposed": len(r.decomposed),
                "dimensions_listed": len(r.dimensions), "ranking": r.ranking,
                "template_calls": r.template_calls, "queries_cold": r.queries,
                "cold_ms": round(cold_ms), "db_ms_cold": round(cold.runner_ms),
                "queries_warm": again.queries, "warm_ms": round(warm_ms, 1),
                "gated_status": gated.status, "gated_calls": gated.template_calls,
                "verified": all(d.verification.ok for d in r.decomposed if d.verification)
                and (r.verification.ok if r.verification else True),
                "reconciliation": [d.reconciliation_difference for d in r.decomposed],
            })  # fmt: skip
            if (kpi, label) in EXAMPLES:
                md += [r.to_markdown(), ""]
    # insight engine with diagnoses, one shared cache
    shared = CachedRunner(runner, layer.templates)
    pair = PAIRS["2025-Q3 vs 2024-Q3"]
    started = time.perf_counter()
    report = InsightEngine(layer, cfg).run(pair, shared, diagnose=True)
    engine_ms = (time.perf_counter() - started) * 1000
    fired = [(i.rule_id, i.diagnosis is not None) for i in report.insights]
    md += ["# Insight with attached diagnosis (2025-Q3 vs 2024-Q3)", "", report.to_markdown(), ""]
    for ins in report.insights:
        if ins.diagnosis is not None:
            md += [ins.diagnosis.to_markdown(), ""]
    result = {
        "generated_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "rules_version": cfg.version,
        "per_kpi": rows,
        "worst_case": max(rows, key=lambda x: x["template_calls"]),
        "slowest_cold": max(rows, key=lambda x: x["cold_ms"]),
        "engine_with_diagnosis": {
            "pair": "2025-Q3 vs 2024-Q3",
            "fired": fired,
            "calls": shared.calls,
            "queries": shared.queries,
            "cache_hits": shared.hits,
            "ms": round(engine_ms),
        },
        "synthetic": True,
    }
    return result, "\n".join(md)


def summary(result: dict[str, Any]) -> str:
    lines = [
        f"# Diagnostics benchmark (rules version {result['rules_version']}, synthetic data)", "",
        "| Pair | KPI | Status | Material | Decomposed / listed | Calls | Cold queries | Cold ms "
        "| DB ms | Warm queries | Warm ms | Gated status (calls) |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]  # fmt: skip
    for r in result["per_kpi"]:
        lines.append(
            f"| {r['pair']} | {r['kpi']} | {r['status']} | {r['material']} | "
            f"{r['dimensions_decomposed']} / {r['dimensions_listed']} | {r['template_calls']} | "
            f"{r['queries_cold']} | {r['cold_ms']} | {r['db_ms_cold']} | {r['queries_warm']} | "
            f"{r['warm_ms']} | {r['gated_status']} ({r['gated_calls']}) |"
        )
    e = result["engine_with_diagnosis"]
    lines += [
        "",
        f"Insight engine with diagnosis ({e['pair']}): fired {e['fired']}, calls {e['calls']}, "
        f"queries {e['queries']}, cache hits {e['cache_hits']}, {e['ms']} ms.",
    ]
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0] if __doc__ else None)
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = ap.parse_args(argv)
    from mgip.agent.graph.runtime import build_analyst  # noqa: PLC0415
    from mgip.agent.llm.fake import FakeGateway  # noqa: PLC0415

    analyst = build_analyst(gateway=FakeGateway({}))  # the gateway is never called
    result, examples = benchmark(analyst.layer, analyst.runner)
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    out = args.out / f"diagnostics-benchmark-v{result['rules_version']}-{stamp}"
    out.mkdir(parents=True, exist_ok=False)
    (out / "benchmark.json").write_text(json.dumps(result, indent=2, default=str), "utf-8")
    (out / "summary.md").write_text(summary(result), "utf-8")
    (out / "examples.md").write_text(examples, "utf-8")
    print(f"written {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
