"""Offline measurement and examples of the Phase 9E business performance summary (FULL dataset).

    python -m mgip.agent.intel.summary_benchmark [--out DIR]

For several reporting periods the summary is built COLD (a fresh ``Backend.run`` cache, so every
distinct template call reaches the production runner: 7C templates as ``mgip_agent`` behind the 7B
validator) and then WARM (the same backend again: the TTL cache answers). Database queries are
counted at the production runner itself. No language model is called; nothing leaves the machine.
Timings describe this machine and the synthetic dataset.
"""

from __future__ import annotations

import argparse
import json
import time
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any

from mgip.agent.intel.summary import BusinessSummary, summary_pair
from mgip.config.settings import PROJECT_ROOT

DEFAULT_OUT = PROJECT_ROOT / "eval" / "results"
CASES = {
    "2025 vs 2024": (date(2025, 1, 1), date(2025, 12, 31), "year_earlier"),
    "2025-Q3 vs 2024-Q3": (date(2025, 7, 1), date(2025, 9, 30), "year_earlier"),
    "2025-Q3 vs 2025-Q2": (date(2025, 7, 1), date(2025, 9, 30), "preceding"),
    "November 2025 vs November 2024": (date(2025, 11, 1), date(2025, 11, 30), "year_earlier"),
    "2023 (no comparison period)": (date(2023, 1, 1), date(2023, 12, 31), "year_earlier"),
}
EXAMPLES = ("2025 vs 2024", "2025-Q3 vs 2024-Q3")


def _row(label: str, s: BusinessSummary, ms: float, db: int) -> dict[str, Any]:
    return {
        "case": label, "status": s.status,
        "sections": {x.spec.id: x.status for x in s.sections},
        "lines": {x.kpi: x.status for sec in s.sections for x in sec.lines},
        "insights": [i.rule_id for sec in s.sections for i in sec.insights],
        "diagnosed": [i.rule_id for sec in s.sections for i in sec.insights if i.diagnosis],
        "executive": len(s.executive),
        "follow_ups": sum(len(sec.follow_ups) for sec in s.sections),
        "template_calls": s.template_calls, "summary_cache_hits": s.cache_hits,
        "db_queries": db, "failures": s.failures, "ms": round(ms),
    }  # fmt: skip


def benchmark(base: Any) -> tuple[dict[str, Any], str]:
    from mgip.agent.graph.workflow import Analyst  # noqa: PLC0415
    from mgip.agent.intel.engine import InsightEngine  # noqa: PLC0415
    from mgip.agent.intel.followups import FollowUpGenerator  # noqa: PLC0415
    from mgip.app.services.backend import AnalystBackend  # noqa: PLC0415

    counter = {"n": 0}

    def counted(template_id: str, params: dict[str, Any]) -> Any:
        counter["n"] += 1
        return base.runner(template_id, params)

    rows: list[dict[str, Any]] = []
    md = ["# Phase 9E business performance summaries (FULL synthetic dataset)", ""]
    for label, (start, end, how) in CASES.items():
        enabled = Analyst(layer=base.layer, gateway=base.gateway, runner=counted,
                          dataset=base.dataset, audit=None, insights=InsightEngine(base.layer),
                          followups=FollowUpGenerator(base.layer))  # fmt: skip
        be = AnalystBackend(enabled, live_gateway_factory=lambda: None)  # a fresh, cold cache
        pair = summary_pair(start, end, how)  # type: ignore[arg-type]
        for phase in ("cold", "warm"):
            before = counter["n"]
            started = time.perf_counter()
            s = be.summary(pair)
            ms = (time.perf_counter() - started) * 1000
            rows.append({"phase": phase, **_row(label, s, ms, counter["n"] - before)})
        if label in EXAMPLES:
            md += [s.to_markdown(), ""]
    cold = [r for r in rows if r["phase"] == "cold"]
    result = {
        "generated_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "runs": rows,
        "max_cold_db_queries": max(r["db_queries"] for r in cold),
        "max_cold_ms": max(r["ms"] for r in cold),
        "synthetic": True,
    }
    return result, "\n".join(md)


def summary(result: dict[str, Any]) -> str:
    lines = ["# Summary benchmark (synthetic data)", "",
             "| Case | Phase | Status | Template calls | Reused in summary | DB queries | ms | "
             "Insights (diagnosed) | Follow-ups |",
             "|---|---|---|---|---|---|---|---|---|"]  # fmt: skip
    for r in result["runs"]:
        lines.append(
            f"| {r['case']} | {r['phase']} | {r['status']} | {r['template_calls']} | "
            f"{r['summary_cache_hits']} | {r['db_queries']} | {r['ms']} | "
            f"{r['insights']} ({r['diagnosed']}) | {r['follow_ups']} |"
        )
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0] if __doc__ else None)
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = ap.parse_args(argv)
    from mgip.agent.graph.runtime import build_analyst  # noqa: PLC0415
    from mgip.agent.llm.fake import FakeGateway  # noqa: PLC0415

    base = build_analyst(gateway=FakeGateway({}))  # the gateway is never called
    result, examples = benchmark(base)
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    out = args.out / f"summary-benchmark-{stamp}"
    out.mkdir(parents=True, exist_ok=False)
    (out / "benchmark.json").write_text(json.dumps(result, indent=2, default=str), "utf-8")
    (out / "summary.md").write_text(summary(result), "utf-8")
    (out / "examples.md").write_text(examples, "utf-8")
    print(f"written {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
