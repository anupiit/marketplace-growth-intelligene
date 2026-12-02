"""Offline calibration of the insight thresholds on the FULL synthetic dataset (Phase 9B).

    python -m mgip.agent.intel.calibrate [--out DIR]

Runs every rule over a fixed set of period pairs (year, half, quarter and month on the same period a
year earlier, plus quarter on the preceding quarter) through the PRODUCTION runner: Phase 7C
templates as ``mgip_agent`` behind the 7B validator. No language model is called (the analyst is
built with an empty fake gateway that is never used) and nothing leaves the machine.

Besides the configured thresholds it re-judges the same cached results with the change thresholds
scaled x0.5 and x2 and the population minimums scaled x0.5 and x2, to show how sensitive each rule
is. Calibration describes the synthetic generator, not a real marketplace.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, date, datetime
from decimal import Decimal
from itertools import pairwise
from pathlib import Path
from typing import Any

from mgip.agent.intel.config import InsightConfig, default_insight_config, load_insight_config
from mgip.agent.intel.engine import InsightEngine
from mgip.agent.intel.execution import Runner
from mgip.agent.intel.model import PeriodPair
from mgip.agent.intel.rules import _month_end
from mgip.agent.semantic.service import TemplateResult
from mgip.config.settings import PROJECT_ROOT

DEFAULT_OUT = PROJECT_ROOT / "eval" / "results"


@dataclass(frozen=True)
class NamedPair:
    family: str
    label: str
    pair: PeriodPair


def pairs() -> list[NamedPair]:
    out: list[NamedPair] = []
    for y in (2024, 2025):
        out.append(NamedPair("yoy_year", str(y),
                             PeriodPair.year_on_year(date(y, 1, 1), date(y, 12, 31))))  # fmt: skip
        for h, (a, b) in enumerate(((1, 6), (7, 12)), start=1):
            out.append(NamedPair("yoy_half", f"{y}-H{h}", PeriodPair.year_on_year(
                date(y, a, 1), _month_end(date(y, b, 1)))))  # fmt: skip
        for q in range(1, 5):
            out.append(NamedPair("yoy_quarter", f"{y}-Q{q}", PeriodPair.year_on_year(
                date(y, 3 * q - 2, 1), _month_end(date(y, 3 * q, 1)))))  # fmt: skip
        for m in range(1, 13):
            out.append(NamedPair("yoy_month", f"{y}-{m:02d}", PeriodPair.year_on_year(
                date(y, m, 1), _month_end(date(y, m, 1)))))  # fmt: skip
    quarters = [(y, q) for y in (2023, 2024, 2025) for q in range(1, 5)]
    for (y0, q0), (y1, q1) in pairwise(quarters):
        out.append(NamedPair("seq_quarter", f"{y1}-Q{q1} vs {y0}-Q{q0}", PeriodPair(
            date(y1, 3 * q1 - 2, 1), _month_end(date(y1, 3 * q1, 1)),
            date(y0, 3 * q0 - 2, 1), _month_end(date(y0, 3 * q0, 1)))))  # fmt: skip
    return out


def scaled(
    cfg: InsightConfig, change: Decimal = Decimal(1), population: Decimal = Decimal(1)
) -> InsightConfig:
    raw = cfg.model_dump(mode="json")
    m = raw["materiality"]
    for k in ("min_relative_change", "min_abs_share_of_larger"):
        m["amount"][k] = str(Decimal(m["amount"][k]) * change)
    for k in ("min_abs_change_pp", "min_relative_change"):
        m["rate"][k] = str(Decimal(m["rate"][k]) * change)
    m["segment_rate"]["min_abs_change_pp"] = str(
        Decimal(m["segment_rate"]["min_abs_change_pp"]) * change
    )
    for section in ("rate", "segment_rate"):
        m[section]["min_population"] = max(1, int(m[section]["min_population"] * population))
    r = raw["rules"]
    for k in ("min_relative_gap_pp", "min_ratio_change"):  # whichever the I01 criterion uses
        if r["I01"].get(k) is not None:
            r["I01"][k] = str(Decimal(r["I01"][k]) * change)
    r["I03"]["min_share_change_pp"] = str(Decimal(r["I03"]["min_share_change_pp"]) * change)
    return InsightConfig.model_validate(raw)


def caching(runner: Runner) -> tuple[Runner, Counter[str]]:
    cache: dict[tuple[str, str], TemplateResult] = {}
    stats: Counter[str] = Counter()

    def run(template_id: str, params: dict[str, Any]) -> TemplateResult:
        key = (template_id, json.dumps(params, sort_keys=True, default=str))
        if key not in cache:
            stats["queries"] += 1
            cache[key] = runner(template_id, params)
        else:
            stats["cache_hits"] += 1
        return cache[key]

    return run, stats


VARIANTS: dict[str, tuple[Decimal, Decimal]] = {
    "configured": (Decimal(1), Decimal(1)),
    "change_x0.5": (Decimal("0.5"), Decimal(1)),
    "change_x2": (Decimal(2), Decimal(1)),
    "population_x0.5": (Decimal(1), Decimal("0.5")),
    "population_x2": (Decimal(1), Decimal(2)),
    "population_x5": (Decimal(1), Decimal(5)),
}


def calibrate(layer: Any, runner: Runner, base: InsightConfig | None = None) -> dict[str, Any]:
    run, stats = caching(runner)
    base = base or default_insight_config()
    variants: dict[str, Any] = {}
    detail: list[dict[str, Any]] = []
    for name, (change, population) in VARIANTS.items():
        engine = InsightEngine(layer, scaled(base, change, population))
        counts: dict[str, Counter[str]] = {r: Counter() for r in engine.rules}
        by_family: dict[str, Counter[str]] = {}
        for np in pairs():
            report = engine.run(np.pair, run)
            for o in report.outcomes:
                counts[o.rule_id][o.status] += 1
                if o.status == "fired":
                    by_family.setdefault(o.rule_id, Counter())[np.family] += 1
                if name == "configured":
                    ins = o.insight
                    detail.append({
                        "family": np.family, "pair": np.label, "rule": o.rule_id,
                        "status": o.status, "reason": o.reason, "measures": dict(o.measures),
                        "insight_id": ins.id if ins else None,
                        "segments": list(ins.segments) if ins else [],
                        "provisional": ins.provisional if ins else None,
                        "verified": ins.verification.ok if ins else None,
                        "observed": [
                            _render(s.text, report) for s in ins.statements
                            if s.kind in ("observed", "measured")
                        ] if ins else [],
                    })  # fmt: skip
        variants[name] = {
            "counts": {r: dict(c) for r, c in counts.items()},
            "fired_by_family": {r: dict(c) for r, c in by_family.items()},
        }
    return {
        "generated_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "rules_version": base.version,
        "pairs": [{"family": p.family, "label": p.label, "pair": p.pair.label} for p in pairs()],
        "pair_families": dict(Counter(p.family for p in pairs())),
        "variants": variants,
        "configured_detail": detail,
        "queries": dict(stats),
        "synthetic": True,
    }


def _render(text: str, report: Any) -> str:
    from mgip.agent.verify import render  # noqa: PLC0415

    return render(text, report.bundle)


def summary_markdown(result: dict[str, Any]) -> str:
    fams = result["pair_families"]
    lines = [
        f"# Insight calibration (rules version {result['rules_version']}, synthetic data)",
        "",
        f"Generated {result['generated_at']}. Pairs: "
        + ", ".join(f"{k} {v}" for k, v in fams.items())
        + f" (total {sum(fams.values())}). Queries {result['queries'].get('queries', 0)}.",
        "",
        "| Rule | Variant | fired | not_fired | not_assessed | not_applicable | unavailable "
        "| rejected |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for rule in sorted(result["variants"]["configured"]["counts"]):
        for name, v in result["variants"].items():
            c = v["counts"][rule]
            lines.append(
                f"| {rule} | {name} | {c.get('fired', 0)} | {c.get('not_fired', 0)} | "
                f"{c.get('not_assessed', 0)} | {c.get('not_applicable', 0)} | "
                f"{c.get('unavailable', 0)} | {c.get('rejected', 0)} |"
            )
    lines += ["", "## Fired (configured thresholds)", ""]
    for d in result["configured_detail"]:
        if d["status"] == "fired":
            seg = f" — {', '.join(d['segments'])}" if d["segments"] else ""
            prov = " (provisional)" if d["provisional"] else ""
            lines.append(f"- **{d['rule']}** {d['family']} {d['pair']}{seg}{prov}")
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None, build: Callable[[], Any] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0] if __doc__ else None)
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--config", type=Path, default=None, help="rules file (default: current)")
    args = ap.parse_args(argv)
    cfg = load_insight_config(args.config) if args.config else default_insight_config()
    if build is None:
        from mgip.agent.graph.runtime import build_analyst  # noqa: PLC0415
        from mgip.agent.llm.fake import FakeGateway  # noqa: PLC0415

        def build() -> Any:
            return build_analyst(gateway=FakeGateway({}))  # the gateway is never called

    analyst = build()
    result = calibrate(analyst.layer, analyst.runner, cfg)
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    out = args.out / f"insight-calibration-v{cfg.version}-{stamp}"  # never overwrites a run
    out.mkdir(parents=True, exist_ok=False)
    (out / "calibration.json").write_text(json.dumps(result, indent=2, default=str), "utf-8")
    (out / "summary.md").write_text(summary_markdown(result), "utf-8")
    print(f"written {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
