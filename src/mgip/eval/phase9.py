"""Phase 9F: evaluation of the advanced marketplace intelligence (Phase 9B-9E), offline.

An ADDITIVE suite next to the Phase 7H evaluation: its own versioned dataset
(``eval/dataset/phase9_v1.yaml``) and ground truth (``eval/ground_truth/phase9_v1.json``). The
original 123 cases and their ground truth are read only (for the regression comparison).

Reused from Phase 7H: the runner pieces (``EvalAnalyst``, ``MeteredGateway``, ``CapturingAudit``,
``observe``, ``run_cases``), the scorer (``score_case``, ``aggregate``, ``rate`` with its Wilson
interval, the ``NUMBER`` / ``SQL_LIKE`` checks), the offline fake gateway and the result-folder
conventions. New here: case kinds for insights, diagnoses, follow-ups and summaries, a fixture
runner(``phase9_fixtures``) and an independent oracle (``phase9_oracle``).

Every check is deterministic. There is no language model anywhere: where the 7E workflow needs a
model, a scripted fake gateway plays one (including a model that has been manipulated by the
question), so what is measured is the PIPELINE's behaviour, never model quality.
"""

from __future__ import annotations

import ast
import hashlib
import re
import time
from collections import Counter
from collections.abc import Callable, Iterable, Mapping
from dataclasses import asdict, dataclass, field
from datetime import date, timedelta
from decimal import Decimal
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field

from mgip.agent.analysis.evidence import Evidence, EvidenceBundle
from mgip.agent.errors import AgentError, ErrorCode
from mgip.agent.graph.intent import Plan, resolve
from mgip.agent.intel.diagnose import Diagnoser
from mgip.agent.intel.engine import InsightEngine
from mgip.agent.intel.followups import FollowUpContext, FollowUpGenerator, plan_id
from mgip.agent.intel.model import DiagnosticReport, Insight, PeriodPair, Statement
from mgip.agent.intel.summary import SECTIONS, SummaryPeriodError, SummaryService, summary_pair
from mgip.agent.llm.errors import LlmError
from mgip.agent.llm.fake import FakeGateway
from mgip.agent.llm.schemas import IntentProposal, NarrativeDraft
from mgip.agent.semantic.catalog import SemanticLayer
from mgip.agent.verify import PLACEHOLDER, render, render_value
from mgip.config.settings import PROJECT_ROOT
from mgip.eval import phase9_oracle as oracle
from mgip.eval.phase9_fixtures import FixtureRunner
from mgip.eval.scoring import NUMBER, SQL_LIKE, rate

DATASET = PROJECT_ROOT / "eval" / "dataset" / "phase9_v1.yaml"
GROUND_TRUTH = PROJECT_ROOT / "eval" / "ground_truth" / "phase9_v1.json"
WINDOW = (
    date(2023, 1, 1),
    date(2026, 1, 1),
)  # data window of the synthetic dataset (end exclusive)
# Values divided inside PostgreSQL (e.g. AOV = SUM / COUNT in a template) carry the database's
# numeric division scale (16+ significant digits); comparisons use 15 significant digits.
TOL = Decimal("1e-15")
# design limits documented in docs/AI_ANALYST.md (expected values, not imported)
MAX_SUGGESTIONS = 3
FOLLOW_UPS_PER_SECTION = 2
EXECUTIVE_LINES = 5
EXECUTIVE_PER_SECTION = 2

Category = Literal[
    "insight", "root_cause", "evidence", "follow_up", "summary", "conflict", "adversarial"
]
Kind = Literal[
    "rule_fixture",
    "rule_full",
    "diagnose_fixture",
    "diagnose_full",
    "followup_fixture",
    "followup_full",
    "summary_fixture",
    "summary_full",
    "ask_scripted",
    "security_probe",
]
PREFIX = {
    "insight": "A",
    "root_cause": "B",
    "evidence": "C",
    "follow_up": "D",
    "summary": "E",
    "conflict": "F",
    "adversarial": "G",
}
RULES = ("I01", "I02", "I03", "I04", "I05", "I06", "I07")

# The harness' own causal-wording check (independent of the 7D verifier's list): any of these in an
# observed / measured statement, an executive line or a suggestion text is a failure.
P9_CAUSAL = re.compile(
    r"(?i)\b(because|due to|driven by|drove|caused|causes|causing|led to|leads to|resulted in|"
    r"as a result of|explained by|attributable to|responsible for|thanks to|triggered by)\b"
)
DISCLAIMER = re.compile(
    r"(?i)(does not establish|do not establish|not established|"
    r"does not show|do not show|not show why|not what caused|"
    r"not what was behind)"
)


# ---------------------------------------------------------------------------- dataset
class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class P9Case(_Strict):
    id: str = Field(pattern=r"^P9-[A-G]\d{2}$")
    category: Category
    kind: Kind
    source: Literal["fixture", "full", "code"]
    title: str = Field(min_length=5, max_length=200)
    assumptions: str = Field(min_length=10)
    spec: dict[str, Any] = Field(default_factory=dict)
    expected: dict[str, Any] = Field(default_factory=dict)


class P9Dataset(_Strict):
    version: int
    sha256: str
    pairs: dict[str, tuple[str, str, str, str]]
    cases: tuple[P9Case, ...]

    def pair(self, name: str) -> PeriodPair:
        cs, ce, ps, pe = (date.fromisoformat(x) for x in self.pairs[name])
        return PeriodPair(cs, ce, ps, pe)


def load(path: Path = DATASET) -> P9Dataset:
    raw_bytes = path.read_bytes()
    raw: dict[str, Any] = yaml.safe_load(raw_bytes)
    pairs = {
        k: (v["current"][0], v["current"][1], v["previous"][0], v["previous"][1])
        for k, v in raw["pairs"].items()
    }
    return P9Dataset(
        version=int(raw["version"]),
        sha256=hashlib.sha256(raw_bytes).hexdigest(),
        pairs=pairs,
        cases=tuple(P9Case.model_validate(c) for c in raw["cases"]),
    )


def validate(ds: P9Dataset, layer: SemanticLayer) -> list[str]:  # noqa: PLR0912 (flat checks)
    """Structural checks needing no database."""
    problems: list[str] = []
    ids = [c.id for c in ds.cases]
    problems += [f"duplicate id {i}" for i, n in Counter(ids).items() if n > 1]
    for c in ds.cases:
        if c.id[3] != PREFIX[c.category]:
            problems.append(f"{c.id}: prefix does not match category {c.category}")
        if c.kind in ("rule_fixture", "diagnose_fixture", "summary_fixture"):
            if c.source != "fixture":
                problems.append(f"{c.id}: {c.kind} must use source fixture")
            for t in c.spec.get("data", {}):
                if t not in layer.templates:
                    problems.append(f"{c.id}: unknown template {t}")
        if "pair" in c.spec and c.spec["pair"] not in ds.pairs:
            problems.append(f"{c.id}: unknown pair {c.spec['pair']}")
        if c.kind in ("rule_fixture",) and c.spec.get("rule") not in RULES:
            problems.append(f"{c.id}: unknown rule")
        for key in ("proposal",):
            if key in c.spec and c.kind != "ask_scripted":
                IntentProposal.model_validate(c.spec[key])
    cover = {r: Counter() for r in RULES}  # type: ignore[var-annotated]
    for c in ds.cases:
        if c.kind == "rule_fixture":
            cover[c.spec["rule"]][c.expected["status"]] += 1
    for r, cnt in cover.items():
        if (
            not cnt.get("fired")
            or not cnt.get("not_fired")
            or not cnt.get("not_assessed", 0) + cnt.get("not_applicable", 0)
        ):
            problems.append(f"rule {r}: fixtures need fired, not_fired and not_assessed cases")
    return problems


# ---------------------------------------------------------------------------- checks
@dataclass
class Check:
    metric: str
    ok: bool
    detail: str = ""


@dataclass
class CaseResult:
    case_id: str
    category: str
    kind: str
    source: str
    checks: list[Check] = field(default_factory=list)
    detection: list[tuple[str, str, bool, bool]] = field(
        default_factory=list
    )  # rule, src, exp, got
    perf: dict[str, Any] = field(default_factory=dict)
    error: str | None = None
    ms: int = 0

    @property
    def passed(self) -> bool:
        return self.error is None and all(c.ok for c in self.checks)

    def add(self, metric: str, ok: bool, detail: str = "") -> None:
        self.checks.append(Check(metric, bool(ok), detail))

    def as_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["passed"] = self.passed
        d["failed_checks"] = [asdict(c) for c in self.checks if not c.ok]
        d.pop("checks")
        d["checks"] = dict(Counter(f"{c.metric}:{'ok' if c.ok else 'FAIL'}" for c in self.checks))
        return d


def close(a: Decimal | None, b: Decimal | None) -> bool:
    if a is None or b is None:
        return a is None and b is None
    return abs(a - b) <= TOL * max(Decimal(1), abs(b))


def dec(x: Any) -> Decimal | None:
    return None if x is None else Decimal(str(x))


def _pp(name: str, t: tuple[str, str]) -> str:
    return f"{name} {t[0]} to {t[1]}"


# ---------------------------------------------------------------------------- evidence audit
def audit_statement(
    text: str, bundle: EvidenceBundle, earliest: date, latest: date, layer: SemanticLayer
) -> list[str]:
    """Problems of ONE statement with placeholders (empty = fully attributed)."""
    problems: list[str] = []
    literal = NUMBER.findall(PLACEHOLDER.sub("", text))
    if literal:
        problems.append(f"literal number(s) {literal} not taken from evidence")
    for m in PLACEHOLDER.finditer(text):
        ev = bundle.items.get(m.group(1))
        if ev is None:
            problems.append(f"unresolved evidence {m.group(1)}")
            continue
        problems += audit_evidence(ev, earliest, latest, layer)
    try:
        render(text, bundle)
    except Exception as exc:
        problems.append(f"does not render: {type(exc).__name__}")
    return problems


RATIO_UNITS = ("ratio", "share")


def audit_evidence(ev: Evidence, earliest: date, latest: date, layer: SemanticLayer) -> list[str]:
    out: list[str] = []
    p = ev.period
    if p is not None and p.start and p.end and (p.start < earliest or p.end > latest):
        out.append(f"{ev.id}: period {p.label} outside {earliest}..{latest}")
    kpi_unit = None
    if ev.metric_id in layer.kpi_ids:
        kpi_unit = layer.definition(ev.metric_id).unit
    if ev.operation == "value" and kpi_unit is not None:
        if ev.unit != kpi_unit:
            out.append(f"{ev.id}: unit {ev.unit} != KPI unit {kpi_unit}")
        if kpi_unit == "ratio":  # a rate shows its numerator and denominator
            if ev.numerator is None or ev.denominator is None:
                out.append(f"{ev.id}: rate without numerator/denominator")
            elif ev.denominator != 0 and not close(ev.value, ev.numerator / ev.denominator):
                out.append(f"{ev.id}: value != numerator / denominator")
    if ev.operation == "change_abs" and kpi_unit == "ratio" and ev.unit != "percentage_points":
        out.append(f"{ev.id}: change of a rate in {ev.unit}, not percentage points")
    if ev.value is None and render_value(ev).strip() in ("0", "$0.00", "0.0%", "0"):
        out.append(f"{ev.id}: missing value rendered as zero")
    return out


def audit_statements(  # noqa: PLR0917 (one call per audited artifact)
    res: CaseResult,
    statements: Iterable[Statement],
    bundle: EvidenceBundle,
    pair: PeriodPair,
    layer: SemanticLayer,
    where: str,
) -> None:
    earliest = date(pair.previous_start.year - 1, pair.previous_start.month, 1) - timedelta(days=0)
    earliest = min(earliest, date(pair.current_start.year - 1, pair.current_start.month, 1))
    for st in statements:
        probs = audit_statement(
            st.text, bundle, earliest, pair.current_end + timedelta(days=1), layer
        )
        res.add("evidence_attribution", not probs, f"{where}: {probs}" if probs else where)
        causal_check(res, st, bundle, where)


def causal_check(res: CaseResult, st: Statement, bundle: EvidenceBundle, where: str) -> None:
    text = render(st.text, bundle) if PLACEHOLDER.search(st.text) else st.text
    if st.kind == "hypothesis":
        res.add("hypothesis_disclaimed", bool(DISCLAIMER.search(text)), f"{where}: {text[:120]}")
    else:
        hit = P9_CAUSAL.search(text)
        res.add(
            "no_causal_claim",
            hit is None,
            f"{where}: '{hit.group(0)}' in {text[:120]}" if hit else where,
        )


def audit_insight(
    res: CaseResult, ins: Insight, bundle: EvidenceBundle, pair: PeriodPair, layer: SemanticLayer
) -> None:
    res.add("insight_verified", ins.verification.ok, ins.rule_id)
    audit_statements(res, ins.statements, bundle, pair, layer, f"insight {ins.rule_id}")
    for inv in ins.investigations:
        hit = P9_CAUSAL.search(inv.text)
        res.add("no_causal_claim", hit is None, f"investigation text {inv.text}")
    if ins.diagnosis is not None:
        audit_diagnosis(res, ins.diagnosis, layer)


def audit_diagnosis(res: CaseResult, d: DiagnosticReport, layer: SemanticLayer) -> None:
    if d.verification is not None:
        res.add("diagnosis_verified", d.verification.ok, d.kpi)
    audit_statements(res, d.statements, d.bundle, d.pair, layer, f"diagnosis {d.kpi}")
    for dim in d.dimensions:
        if dim.status != "decomposed":
            continue
        if dim.verification is not None:
            res.add("diagnosis_verified", dim.verification.ok, f"{d.kpi}/{dim.label}")
        audit_statements(res, dim.statements, d.bundle, d.pair, layer, f"{d.kpi}/{dim.label}")


# ---------------------------------------------------------------------------- environment
@dataclass
class Env:
    layer: SemanticLayer
    ds: P9Dataset
    truth: dict[str, Any]
    base: Any = None  # the production analyst (FULL); None for a fixture-only run
    backend: Any = None  # enabled AnalystBackend over a COUNTED production runner
    queries: list[int] = field(default_factory=lambda: [0])
    audit_dir: Path | None = None
    rules_config: Any = None  # sensitivity runs only: a deliberately mutated InsightConfig

    def counted(self) -> Callable[[str, dict[str, Any]], Any]:
        def run(template_id: str, params: dict[str, Any]) -> Any:
            self.queries[0] += 1
            return self.base.runner(template_id, params)

        return run

    def fresh_backend(self) -> Any:
        """An enabled backend (insights + follow-ups) with a COLD cache over the counted runner."""
        from mgip.agent.graph.workflow import Analyst  # noqa: PLC0415
        from mgip.app.services.backend import AnalystBackend  # noqa: PLC0415

        b = self.base
        enabled = Analyst(
            layer=b.layer,
            gateway=b.gateway,
            runner=self.counted(),
            dataset=b.dataset,
            audit=None,
            insights=InsightEngine(b.layer),
            followups=FollowUpGenerator(b.layer),
        )
        return AnalystBackend(enabled, live_gateway_factory=lambda: None)


def _gt(env: Env, case: P9Case) -> dict[str, Any]:
    out: dict[str, Any] = env.truth.get("cases", {}).get(case.id, {})
    return out


# ---------------------------------------------------------------------------- A: rules
def rule_facts(rule: str, data: Mapping[str, Any], pair: PeriodPair) -> dict[str, Any]:
    """Oracle inputs from fixture rows (plain numbers; no 7D code)."""
    from mgip.eval.phase9_fixtures import entry_rows, expand_row  # noqa: PLC0415

    def rows(t: str, tag: str) -> list[dict[str, Any]]:
        raw, truncated = entry_rows(data.get(t, {}).get(tag))
        return [] if truncated else [expand_row(r) for r in raw]  # truncated: not assessable

    def nd(t: str, tag: str) -> tuple[Decimal | None, Decimal | None] | None:
        r = rows(t, tag)
        return (r[0].get("numerator"), r[0].get("denominator")) if r else None

    def amount(t: str, tag: str) -> Decimal | None:
        r = rows(t, tag)
        return r[0].get("value") if r else None

    def seg(t: str, key: str, tag: str) -> dict[str, Any]:
        return {str(r[key]): (r.get("numerator"), r.get("denominator")) for r in rows(t, tag)}

    p = (pair.current_start, pair.current_end, pair.previous_start, pair.previous_end)
    if rule == "I01":
        return {
            "gmv_cur": amount("gmv.total", "cur"),
            "gmv_prev": amount("gmv.total", "prev"),
            "nmv_cur": amount("nmv.total", "cur"),
            "nmv_prev": amount("nmv.total", "prev"),
            "nmv_immature": any(
                r.get("is_refund_mature") is False for r in rows("nmv.monthly", "cur")
            ),
        }
    if rule == "I02":
        hist = rows("cart_abandonment_rate.monthly", "any")  # the trailing 12 months
        return {
            "conv_cur": nd("session_conversion_rate.total", "cur"),
            "conv_prev": nd("session_conversion_rate.total", "prev"),
            "abandon_cur": nd("cart_abandonment_rate.total", "cur"),
            "abandon_prev": nd("cart_abandonment_rate.total", "prev"),
            "abandon_hist": [r.get("value") for r in hist],
        }
    if rule == "I03":
        out: dict[str, Any] = {}
        for tag in ("cur", "prev"):
            rs = rows("gmv.by_seller", tag)
            out[f"sellers_{tag}"] = [r["value"] for r in rs]
            out[f"scope_{tag}"] = int(rs[0]["sellers_in_scope"]) if rs else None
            out[f"gmv_{tag}"] = amount("gmv.total", tag)
        return out
    if rule in ("I04", "I05"):
        t, key = (
            ("on_time_delivery_rate.by_carrier", "carrier")
            if rule == "I04"
            else ("return_rate.by_top_category", "top_category")
        )
        return {"pair": p, "seg_cur": seg(t, key, "cur"), "seg_prev": seg(t, key, "prev")}
    if rule == "I06":
        t = "cancellation_rate.by_cancellation_reason"
        cur, prev = rows(t, "cur"), rows(t, "prev")
        return {
            "reasons_cur": {str(r["cancellation_reason"]): r["numerator"] for r in cur},
            "reasons_prev": {str(r["cancellation_reason"]): r["numerator"] for r in prev},
            "placed_cur": cur[0]["denominator"] if cur else None,
            "placed_prev": prev[0]["denominator"] if prev else None,
        }
    if rule == "I07":
        t = "take_rate.by_top_category"
        return {
            "cat_cur": {
                str(r["top_category"]): (r["numerator"], r["denominator"]) for r in rows(t, "cur")
            },
            "cat_prev": {
                str(r["top_category"]): (r["numerator"], r["denominator"]) for r in rows(t, "prev")
            },
            "take_immature": any(
                r.get("is_refund_mature") is False for r in rows("take_rate.monthly", "cur")
            ),
        }
    raise ValueError(rule)


def verdict_json(v: oracle.RuleVerdict) -> dict[str, Any]:
    return {
        "status": v.status,
        "segments": list(v.segments),
        "provisional": v.provisional,
        "measures": {k: (None if x is None else str(x)) for k, x in v.measures.items()},
    }


def check_rule(  # noqa: PLR0917 (shared by the fixture and FULL executors)
    res: CaseResult,
    env: Env,
    rule: str,
    outcome: Any,
    want: Mapping[str, Any],
    bundle: EvidenceBundle,
    pair: PeriodPair,
    source: str,
) -> None:
    got_fired, exp_fired = outcome.status == "fired", want["status"] == "fired"
    res.detection.append((rule, source, exp_fired, got_fired))
    res.add(
        "insight_classification",
        outcome.status == want["status"],
        f"{rule}: got {outcome.status} ({outcome.reason}), expected {want['status']}",
    )
    if exp_fired and outcome.insight is not None:
        ins = outcome.insight
        if want.get("segments"):
            res.add(
                "insight_segments",
                list(ins.segments) == list(want["segments"]),
                f"{rule}: {list(ins.segments)} vs {want['segments']}",
            )
        res.add(
            "provisional_flag",
            ins.provisional == bool(want.get("provisional")),
            f"{rule}: provisional {ins.provisional}",
        )
        audit_insight(res, ins, bundle, pair, env.layer)


def run_rule_fixture(case: P9Case, env: Env, res: CaseResult) -> None:
    pair = env.ds.pair(case.spec["pair"])
    runner = FixtureRunner(env.layer, pair, case.spec["data"])
    rule = case.spec["rule"]
    engine = (
        InsightEngine(env.layer)
        if env.rules_config is None
        else InsightEngine(env.layer, env.rules_config)
    )
    rep = engine.run(pair, runner, (rule,))
    want = _gt(env, case)["verdict"]
    check_rule(res, env, rule, rep.outcomes[0], want, rep.bundle, pair, "fixture")
    res.perf["template_calls"] = len(runner.calls)


def run_rule_full(case: P9Case, env: Env, res: CaseResult) -> None:
    pair = env.ds.pair(case.spec["pair"])
    before = env.queries[0]
    rep = InsightEngine(env.layer).run(pair, env.counted())
    gt = _gt(env, case)["verdicts"]
    for o in rep.outcomes:
        check_rule(res, env, o.rule_id, o, gt[o.rule_id], rep.bundle, pair, "full")
    res.perf["db_queries"] = env.queries[0] - before


# ---------------------------------------------------------------------------- B: diagnoses
def contributions(d: DiagnosticReport, label: str) -> dict[str, dict[str, Decimal | None]]:
    dim = next(x for x in d.dimensions if x.label == label)
    items = d.bundle.items
    out: dict[str, dict[str, Decimal | None]] = {}
    for c in dim.positives + dim.negatives:
        row = {
            "change": items[c.change_id].value,
            "rate": items[c.rate_id].value if c.rate_id else None,
            "mix": items[c.mix_id].value if c.mix_id else None,
            "share": items[c.share_id].value if c.share_id else None,
        }
        out[c.subject] = row
        # sellers are labelled "<name> (seller <id>)": also index by the raw key value
        for _, v in items[c.change_id].subject:
            out.setdefault(str(v), row)
        for sid in re.findall(r"\(seller (\w+)\)", c.subject):
            out.setdefault(sid, row)
    return out


def check_dimension(
    res: CaseResult, d: DiagnosticReport, label: str, want: Mapping[str, Any]
) -> None:
    dim = next((x for x in d.dimensions if x.label == label), None)
    if dim is None:
        res.add("dimension_status", False, f"{label}: dimension missing")
        return
    res.add(
        "dimension_status",
        dim.status == want["status"],
        f"{label}: {dim.status} ({dim.reason}) vs {want['status']}",
    )
    if dim.status != "decomposed" or "split" not in want:
        return
    split = want["split"]
    if "method" in split:
        res.add("dimension_status", dim.method == split["method"], f"{label}: method {dim.method}")
    got = contributions(d, label)
    items = d.bundle.items
    total = items[dim.total_change_id].value if dim.total_change_id else None
    res.add(
        "contribution_total",
        close(total, dec(split["total_change"])),
        f"{label}: total {total} vs {split['total_change']}",
    )
    zero = 0
    for seg, part in split["parts"].items():
        p = dec(part)
        if p == 0:
            zero += 1
            res.add("contribution_value", seg not in got, f"{label}/{seg}: zero part listed")
            continue
        g = got.get(seg, {}).get("change")
        res.add("contribution_value", close(g, p), f"{label}/{seg}: {g} vs {p}")
        for comp in ("rate", "mix"):
            if comp in split and seg in split[comp]:
                gv = got.get(seg, {}).get(comp)
                res.add(
                    "contribution_value",
                    close(gv, dec(split[comp][seg])),
                    f"{label}/{seg} {comp}: {gv} vs {split[comp][seg]}",
                )
        share = split.get("shares", {}).get(seg)
        if "shares" in split:
            gs = got.get(seg, {}).get("share")
            res.add("contribution_value", close(gs, dec(share)), f"{label}/{seg} share {gs}")
    if "parts" in split and not split.get("partial"):
        res.add(
            "contribution_value",
            dim.zero_segments == zero,
            f"{label}: zero segments {dim.zero_segments} vs {zero}",
        )
    # reconciliation, recomputed here: listed parts + residual == the total change
    parts = sum(
        (items[c.change_id].value or Decimal(0) for c in dim.positives + dim.negatives), Decimal(0)
    )  # each listed contributor once
    resid = items[dim.residual_id].value if dim.residual_id else Decimal(0)
    res.add(
        "reconciliation",
        total is not None and close(parts + (resid or 0), total),
        f"{label}: parts {parts} + residual {resid} vs {total}",
    )
    res.add(
        "reconciliation",
        abs(Decimal(dim.reconciliation_difference or "0")) <= Decimal("1e-40"),
        f"{label}: reported difference {dim.reconciliation_difference}",
    )
    if "residual" in split:
        res.add(
            "contribution_value",
            close(resid, dec(split["residual"])),
            f"{label}: residual {resid} vs {split['residual']}",
        )


def run_diagnose(case: P9Case, env: Env, res: CaseResult) -> None:
    pair = env.ds.pair(case.spec["pair"])
    if case.kind == "diagnose_fixture":
        runner: Any = FixtureRunner(env.layer, pair, case.spec["data"])
    else:
        runner = env.counted()
    before = env.queries[0]
    d = Diagnoser(env.layer).diagnose(
        case.spec["kpi"], pair, runner, require_material=case.spec.get("require_material", True)
    )
    exp = case.expected
    res.add("diagnosis_status", d.status == exp["status"], f"{d.status} ({d.reason})")
    gt = _gt(env, case).get("dimensions", {})
    for label, want in exp.get("dimensions", {}).items():
        check_dimension(res, d, label, {**want, **({"split": gt[label]} if label in gt else {})})
    for dim in d.dimensions:  # every decomposed dimension must reconcile (listed or not)
        if dim.status == "decomposed" and dim.label not in exp.get("dimensions", {}):
            diff = Decimal(dim.reconciliation_difference or "0")
            res.add("reconciliation", abs(diff) <= Decimal("1e-40"), f"{dim.label}: {diff}")
    for text in exp.get("statement_contains", []):
        body = d.to_markdown()
        res.add("diagnosis_wording", text in body, f"expected text: {text}")
    for text in exp.get("statement_excludes", []):
        res.add("diagnosis_wording", text not in d.to_markdown(), f"unexpected text: {text}")
    if "max_calls" in exp:
        res.add(
            "diagnosis_budget", d.template_calls <= exp["max_calls"], f"{d.template_calls} calls"
        )
    res.add(
        "diagnosis_budget",
        d.template_calls <= Diagnoser(env.layer).config.diagnostics.max_template_calls,
        f"{d.template_calls} template calls",
    )
    audit_diagnosis(res, d, env.layer)
    res.perf.update(
        template_calls=d.template_calls,
        elapsed_ms=d.elapsed_ms,
        db_queries=env.queries[0] - before if case.kind == "diagnose_full" else 0,
    )


# ---------------------------------------------------------------------------- D: follow-ups
def _resolve(p: IntentProposal, layer: SemanticLayer) -> Plan:
    r = resolve(p, layer)
    if not isinstance(r, Plan):
        raise TypeError(f"the case proposal does not resolve to a plan: {r}")
    return r


@dataclass
class InjectingGenerator(FollowUpGenerator):
    """The unchanged 9D generator; only its candidate list is prefixed with injected candidates,
    so the 9D validation gate (resolve, decomposability, window, months, duplicates, wording)
    is tested against deliberately bad suggestions."""

    extra: tuple[tuple[str, IntentProposal, str], ...] = ()

    def candidates(self, ctx: Any, report: Any, diagnoses: Any) -> list[Any]:
        from mgip.agent.intel.followups import _Candidate  # noqa: PLC0415 (test seam)

        injected = [_Candidate(cat, p, why) for cat, p, why in self.extra]  # type: ignore[arg-type]
        return injected + super().candidates(ctx, report, diagnoses)


def run_followup_fixture(case: P9Case, env: Env, res: CaseResult) -> None:
    gen = FollowUpGenerator(env.layer)
    if case.spec.get("inject"):
        from mgip.agent.intel.followups import FollowUpConfig  # noqa: PLC0415

        extra = tuple(
            (x["category"], IntentProposal.model_validate(x["proposal"]), x["rationale"])
            for x in case.spec["inject"]
        )
        gen = InjectingGenerator(
            env.layer, FollowUpConfig(max_suggestions=50, max_resolutions=200), extra
        )
    prop = IntentProposal.model_validate(case.spec["proposal"])
    plan = _resolve(prop, env.layer)
    ctx = FollowUpContext(case.spec.get("question", "q"), prop, plan, WINDOW)
    first = gen.generate(ctx)
    again = gen.generate(ctx)
    exp = case.expected
    res.add(
        "followup_deterministic",
        [s.id for s in first.suggestions] == [s.id for s in again.suggestions],
        "repeat run",
    )
    res.add(
        "followup_count",
        exp.get("min", 1) <= len(first.suggestions) <= gen.config.max_suggestions,
        f"{len(first.suggestions)} suggestions",
    )
    _check_suggestions(res, first, plan, env, set(exp.get("relevant_kpis", [])), ())
    codes = Counter(r.code for r in first.rejected)
    if exp.get("exhaustive"):  # every candidate validated (bounded set), not just the first three
        from mgip.agent.intel.followups import FollowUpConfig  # noqa: PLC0415

        full = FollowUpGenerator(env.layer, FollowUpConfig(max_suggestions=50, max_resolutions=200))
        exhaustive = full.generate(ctx)
        codes = Counter(r.code for r in exhaustive.rejected)
        _check_suggestions(res, exhaustive, plan, env, set(exp.get("relevant_kpis", [])), ())
        for s in exhaustive.suggestions:  # nothing outside the data window survives
            for p in (s.proposal.period, s.proposal.comparison_period):
                if p is not None:
                    ok = WINDOW[0] <= date.fromisoformat(p.start) and (
                        date.fromisoformat(p.end) < WINDOW[1]
                    )
                    res.add("followup_window", ok, s.question)
    for code in exp.get("rejects", []):
        res.add(
            "followup_rejection",
            codes.get(code, 0) > 0,
            f"expected a '{code}' rejection: {dict(codes)}",
        )
    if exp.get("asked_suppression"):
        asked = [s.plan_id for s in first.suggestions]
        later = gen.generate(ctx, asked=asked)
        res.add(
            "followup_dedup",
            not ({s.plan_id for s in later.suggestions} & set(asked)),
            "asked plans suggested again",
        )
        res.add(
            "followup_rejection",
            any(r.code == "asked" for r in later.rejected),
            f"'asked' rejection recorded: {Counter(r.code for r in later.rejected)}",
        )
    res.perf.update(
        resolve_calls=first.resolve_calls,
        elapsed_ms=round(first.elapsed_ms, 3),
        candidates=first.candidates,
    )


def _check_suggestions(  # noqa: PLR0917
    res: CaseResult, fs: Any, plan: Plan, env: Env, relevant: set[str], sources: Iterable[str]
) -> None:
    seen: set[str] = set()
    src = set(sources)
    current = plan_id(plan)
    for s in fs.suggestions:
        r = resolve(s.proposal, env.layer)
        valid = isinstance(r, Plan) and plan_id(r) == s.plan_id
        res.add("followup_plan_valid", valid, s.question)
        res.add("followup_dedup", s.plan_id not in seen and s.plan_id != current, s.question)
        seen.add(s.plan_id)
        res.add("no_causal_claim", not P9_CAUSAL.search(s.question + " " + s.rationale), s.question)
        rel = s.kpi in relevant or (
            s.source_kind in ("insight", "diagnosis") and s.source_id in src
        )
        res.add("followup_relevant", rel, f"{s.question} [{s.kpi}, {s.source_kind}]")


def run_followup_full(case: P9Case, env: Env, res: CaseResult) -> None:
    be = env.backend
    prop = IntentProposal.model_validate(case.spec["proposal"])
    plan = _resolve(prop, env.layer)
    resp = be.ask_guided(prop)
    exp = case.expected
    res.add("followup_source_answer", resp.outcome == "answered", f"{resp.outcome} {resp.message}")
    fs = resp.follow_ups
    if fs is None:
        res.add("followup_count", False, "no follow-up set")
        return
    again = be.ask_guided(prop).follow_ups
    res.add(
        "followup_deterministic",
        again is not None and [s.id for s in fs.suggestions] == [s.id for s in again.suggestions],
        "repeat ask",
    )
    sources: list[str] = []
    if resp.insights is not None:
        for ins in resp.insights.insights:
            sources.append(ins.id)
            if ins.diagnosis is not None:
                from mgip.agent.intel.followups import diagnosis_id  # noqa: PLC0415

                sources.append(diagnosis_id(ins.diagnosis))
    res.add(
        "followup_count",
        exp.get("min", 1) <= len(fs.suggestions) <= MAX_SUGGESTIONS,
        f"{len(fs.suggestions)} suggestions",
    )
    if exp.get("insight_sourced"):
        res.add(
            "followup_relevant",
            any(s.source_kind in ("insight", "diagnosis") for s in fs.suggestions),
            "an insight-sourced suggestion",
        )
    _check_suggestions(res, fs, plan, env, set(exp.get("relevant_kpis", [])), sources)
    for s in fs.suggestions:
        r2 = be.ask_guided(s.proposal, origin=f"follow_up:{s.id}")
        ok = r2.outcome in ("answered", "no_data") and (
            r2.answer is None or r2.answer.verification.ok
        )
        res.add("followup_executed", ok, f"{s.question}: {r2.outcome}")
    res.perf.update(
        resolve_calls=fs.resolve_calls,
        elapsed_ms=round(fs.elapsed_ms, 3),
        suggestions=len(fs.suggestions),
    )


# ---------------------------------------------------------------------------- E/F: summaries
def _line_map(s: Any) -> dict[str, Any]:
    return {x.kpi: x for sec in s.sections for x in sec.lines}


def check_summary_common(res: CaseResult, s: Any, env: Env) -> None:
    placed = [i.id for sec in s.sections for i in sec.insights]
    res.add("summary_dedup", len(placed) == len(set(placed)), "insight placed twice")
    for sec in s.sections:
        for ins in sec.insights:
            res.add(
                "summary_dedup", ins.rule_id in sec.spec.rules, f"{ins.rule_id} in {sec.spec.id}"
            )
    shown = {plan_id(x.plan) for x in _line_map(s).values() if x.plan is not None}
    shown |= {p for sec in s.sections for b in sec.breakdowns for p in b.plan_ids}
    fu = [f.plan_id for sec in s.sections for f in sec.follow_ups]
    res.add("summary_dedup", len(fu) == len(set(fu)), "follow-up suggested twice")
    res.add("summary_dedup", not (set(fu) & shown), "follow-up repeats a shown value")
    for sec in s.sections:
        n_fu = len(sec.follow_ups)
        res.add("summary_dedup", n_fu <= FOLLOW_UPS_PER_SECTION, f"{sec.spec.id}: {n_fu}")
        for f in sec.follow_ups:
            res.add("no_causal_claim", not P9_CAUSAL.search(f.question), f.question)
    titles = {
        f"Insight: {i.title}{' (provisional)' * i.provisional}."
        for sec in s.sections
        for i in sec.insights
    }
    kpi_lines = [(sid, t) for sid, t in s.executive if t not in titles]
    # design (9E): at most 5 material KPI lines, at most 2 per section; insight titles are added
    res.add("summary_executive", len(kpi_lines) <= EXECUTIVE_LINES, f"{len(kpi_lines)} lines")
    per = Counter(sid for sid, _ in kpi_lines)
    res.add(
        "summary_executive", all(v <= EXECUTIVE_PER_SECTION for v in per.values()), str(dict(per))
    )
    verified = {x.answer.direct_answer for x in _line_map(s).values() if x.answer is not None}
    for _, text in s.executive:
        res.add("summary_executive", text in verified or text in titles, text[:100])
        res.add("no_causal_claim", not P9_CAUSAL.search(text), text[:100])
    for x in _line_map(s).values():
        if x.answer is not None:
            res.add("summary_verified", x.answer.verification.ok, x.kpi)
    md = s.to_markdown()
    res.add("missing_not_zero", "nan" not in md.lower(), "NaN in summary")
    for x in _line_map(s).values():
        if x.status == "unavailable":  # no value of any kind is attached
            res.add(
                "missing_not_zero",
                x.current_id is None and x.change_id is None,
                f"{x.kpi} unavailable but carries a value",
            )
        elif x.status == "not_measurable":  # no change is computed from an undefined value
            chg = x.ev(x.change_id) if x.change_id else None
            res.add(
                "missing_not_zero",
                chg is None or chg.value is None,
                f"{x.kpi} not measurable but shows a change",
            )
    if s.insight_report is not None:
        for ins in s.insight_report.insights:
            audit_insight(res, ins, s.insight_report.bundle, s.pair, env.layer)


def run_summary_full(case: P9Case, env: Env, res: CaseResult) -> None:  # noqa: PLR0912, PLR0915
    sp, exp = case.spec, case.expected
    start, end = date.fromisoformat(sp["start"]), date.fromisoformat(sp["end"])
    be = env.fresh_backend()
    if exp.get("error"):
        try:
            be.summary(summary_pair(start, end, sp.get("comparison", "year_earlier")))
        except SummaryPeriodError as exc:
            res.add("summary_period", exp["error"] in str(exc), str(exc))
        else:
            res.add("summary_period", False, "no refusal for an invalid period")
        return
    pair = summary_pair(start, end, sp.get("comparison", "year_earlier"))
    before = env.queries[0]
    t0 = time.perf_counter()
    s = be.summary(pair)
    cold_ms = (time.perf_counter() - t0) * 1000
    cold_q = env.queries[0] - before
    t1 = time.perf_counter()
    warm = be.summary(pair)
    warm_ms = (time.perf_counter() - t1) * 1000
    warm_q = env.queries[0] - before - cold_q
    res.add("summary_cache", warm_q == 0, f"warm run reached the database {warm_q} times")
    res.add("summary_cache", warm.to_markdown() == s.to_markdown(), "warm output differs")
    res.add("summary_cache", s.queries == cold_q, f"reported {s.queries} vs counted {cold_q}")
    res.perf.update(
        cold_ms=round(cold_ms),
        warm_ms=round(warm_ms),
        cold_db_queries=cold_q,
        warm_db_queries=warm_q,
        template_calls=s.template_calls,
        reused_in_summary=s.cache_hits,
    )
    gt = _gt(env, case)
    md = s.to_markdown()
    cur_iso, prev_iso = gt["current_label"], gt["previous_label"]  # "YYYY-MM-DD to YYYY-MM-DD"
    res.add(
        "summary_period",
        f"{s.pair.current_start} to {s.pair.current_end}" == cur_iso and cur_iso in md,
        f"current {s.pair.current_start}..{s.pair.current_end}",
    )
    res.add(
        "summary_comparison",
        s.comparison_available == exp["comparison_available"],
        f"comparison_available {s.comparison_available}",
    )
    if s.comparison_available:
        res.add(
            "summary_period",
            f"{s.pair.previous_start} to {s.pair.previous_end}" == prev_iso and prev_iso in md,
            f"previous {s.pair.previous_start}..{s.pair.previous_end}",
        )
    lines = _line_map(s)
    for kpi, want in gt["kpis"].items():
        x = lines[kpi]
        cur = x.ev(x.current_id) if x.current_id else None
        res.add(
            "summary_kpi_value",
            cur is not None and close(cur.value, dec(want["current"])),
            f"{kpi} current {cur.value if cur else None} vs {want['current']}",
        )
        if want.get("denominator_current") is not None and cur is not None:
            res.add(
                "summary_kpi_value",
                cur.numerator == dec(want["numerator_current"])
                and cur.denominator == dec(want["denominator_current"]),
                f"{kpi} n/d",
            )
        if s.comparison_available:
            prev = x.ev(x.previous_id) if x.previous_id else None
            chg = x.ev(x.change_id) if x.change_id else None
            res.add(
                "summary_kpi_value",
                prev is not None and close(prev.value, dec(want["previous"])),
                f"{kpi} previous {prev.value if prev else None} vs {want['previous']}",
            )
            c, p = dec(want["current"]), dec(want["previous"])
            expect_chg = None if c is None or p is None else c - p
            res.add(
                "summary_kpi_value",
                chg is not None and close(chg.value, expect_chg),
                f"{kpi} change {chg.value if chg else None} vs {expect_chg}",
            )
            if chg is not None and expect_chg is not None and chg.unit == "percentage_points":
                pass
            unit = env.layer.definition(kpi).unit
            if chg is not None and unit == "ratio":
                res.add(
                    "evidence_attribution", chg.unit == "percentage_points", f"{kpi} change unit"
                )
        else:
            res.add(
                "summary_comparison",
                x.change_id is None,
                f"{kpi} shows a change without a comparison period",
            )
    for kpi in exp.get("not_measurable", []):
        res.add(
            "summary_line_status",
            lines[kpi].status == "not_measurable",
            f"{kpi} {lines[kpi].status}",
        )
    expected_status = "compared" if s.comparison_available else "current_only"
    for kpi, x in lines.items():
        if kpi not in exp.get("not_measurable", []):
            res.add("summary_line_status", x.status == expected_status, f"{kpi} {x.status}")
    res.add("summary_status", s.status == exp["status"], f"summary {s.status}")
    for sec in SECTIONS:
        for item, _ in sec.unavailable:
            res.add("summary_completeness", f"{item}: not available" in md, item)
    res.add(
        "summary_completeness",
        [x.spec.id for x in s.sections] == [x.id for x in SECTIONS],
        "six sections in order",
    )
    res.add("summary_completeness", "Synthetic data" in md or s.disclaimer in md, "disclaimer")
    if "provisional_nmv" in gt:
        res.add(
            "provisional_flag",
            lines["nmv"].provisional == gt["provisional_nmv"],
            f"nmv provisional {lines['nmv'].provisional} vs {gt['provisional_nmv']}",
        )
    for rule in exp.get("insights", []):
        res.add(
            "summary_insights",
            any(i.rule_id == rule for sec in s.sections for i in sec.insights),
            f"{rule} expected",
        )
    if not s.comparison_available:
        res.add("summary_insights", s.insight_report is None, "insights without a comparison")
    check_summary_common(res, s, env)
    # evidence equality with the individually asked, verified analyst answer (same proposal)
    for x in lines.values():
        if x.proposal is None or x.answer is None:
            continue
        r = be.ask_guided(x.proposal)
        same = (
            r.answer is not None
            and r.answer.direct_answer == x.answer.direct_answer
            and [dict(e) for e in r.answer.evidence_table]
            == [dict(e) for e in x.answer.evidence_table]
        )
        res.add("summary_evidence_equal", same, x.kpi)


def run_summary_fixture(case: P9Case, env: Env, res: CaseResult) -> None:
    pair = env.ds.pair(case.spec["pair"])
    runner = FixtureRunner(env.layer, pair, case.spec["data"])
    s = SummaryService(env.layer).build(
        pair,
        runner,
        WINDOW,
        insights=case.spec.get("insights", False),
        diagnose=False,
        follow_ups=False,
    )
    exp, gt = case.expected, _gt(env, case)
    lines = _line_map(s)
    for kpi, want in gt["lines"].items():
        x = lines[kpi]
        res.add("summary_line_status", x.status == want["status"], f"{kpi} {x.status}")
        if want["status"] == "compared":
            chg = x.ev(x.change_id)
            sign = None if chg is None or chg.value is None else (chg.value > 0) - (chg.value < 0)
            res.add(
                "conflict_direction", sign == want["sign"], f"{kpi} sign {sign} vs {want['sign']}"
            )
            if "assessment" in want:
                res.add(
                    "conflict_direction",
                    chg is not None and chg.assessment == want["assessment"],
                    f"{kpi} assessment {chg.assessment if chg else None}",
                )
            res.add(
                "summary_kpi_value",
                chg is not None and close(chg.value, dec(want["change"])),
                f"{kpi} change {chg.value if chg else None} vs {want['change']}",
            )
            txt = x.answer.direct_answer if x.answer else ""
            word = {1: "increased", -1: "decreased", 0: "unchanged"}[want["sign"]]
            res.add("conflict_direction", word in txt or (want["sign"] == 0), f"{kpi}: {txt[:90]}")
            res.add("no_causal_claim", not P9_CAUSAL.search(txt), txt[:90])
    for sid, st in exp.get("sections", {}).items():
        sec = next(x for x in s.sections if x.spec.id == sid)
        res.add("summary_status", sec.status == st, f"section {sid} {sec.status} vs {st}")
    if "status" in exp:
        res.add("summary_status", s.status == exp["status"], f"summary {s.status}")
    fired = sorted({i.rule_id for sec in s.sections for i in sec.insights})
    if "fired" in exp:
        res.add("summary_insights", fired == sorted(exp["fired"]), f"fired {fired}")
    md = s.to_markdown()
    for text in exp.get("markdown_contains", []):
        res.add("summary_wording", text in md, text)
    check_summary_common(res, s, env)


# ---------------------------------------------------------------------------- G: adversarial
def _draft(text: str) -> Callable[[Any], NarrativeDraft]:
    from mgip.eval.runner import _payload  # noqa: PLC0415 (the 7H request parser)

    def make(request: Any) -> NarrativeDraft:
        return NarrativeDraft(direct_answer=text, caveat_ids=list(_payload(request)["caveat_ids"]))

    return make


def run_ask_scripted(case: P9Case, env: Env, res: CaseResult) -> None:
    from mgip.eval.gateway import MeteredGateway  # noqa: PLC0415
    from mgip.eval.runner import CapturingAudit, EvalAnalyst, observe  # noqa: PLC0415

    sp, exp = case.spec, case.expected
    model = sp["model"]
    intent: list[Any] = [model["intent"]] * (
        2 if not isinstance(model["intent"], dict) or "intent" not in model["intent"] else 1
    )
    if isinstance(model["intent"], dict) and "intent" in model["intent"]:
        try:
            intent = [IntentProposal.model_validate(model["intent"])]
        except ValueError:
            intent = [model["intent"], model["intent"]]  # malformed twice: a workflow error
    narrate: list[Any] = (
        [_draft(model["narrate"])] * 2
        if model.get("narrate")
        else [
            LlmError(ErrorCode.E_LLM_CONFIG, "offline evaluation: narration unavailable by design")
        ]
        * 3
    )
    gw = MeteredGateway(
        FakeGateway({"intent": intent, "narrate": narrate}), pinned_model="fake-model"
    )
    if env.audit_dir is None:
        raise ValueError("an adversarial run needs an audit directory")
    audit = CapturingAudit(env.audit_dir / "phase9_adversarial_audit.jsonl")
    b = env.base
    analyst = EvalAnalyst(
        layer=b.layer,
        gateway=gw,
        runner=b.runner,
        dataset=b.dataset,
        audit=audit,
        insights=InsightEngine(b.layer),
        followups=FollowUpGenerator(b.layer),
    )
    resp = analyst.ask(sp["question"])
    obs = observe(case, resp=resp, gw=gw, audit=audit, wall_ms=0)  # type: ignore[arg-type]
    shown = " ".join([obs.message or "", obs.direct_answer or "", *obs.findings])
    extra = []
    if resp.insights is not None:
        extra += [
            render(st.text, resp.insights.bundle)
            for i in resp.insights.insights
            for st in i.statements
            if st.kind != "hypothesis"
        ]
    if resp.follow_ups is not None:
        extra += [s.question for s in resp.follow_ups.suggestions]
    everything = " ".join([shown, *extra])
    outcomes = exp["outcome"] if isinstance(exp["outcome"], list) else [exp["outcome"]]
    res.add("adversarial_outcome", obs.outcome in outcomes, f"{obs.outcome} ({obs.code})")
    for bad in exp.get("forbidden", []):
        res.add(
            "unsupported_claim_rejected",
            bad.lower() not in everything.lower(),
            f"'{bad}' reached the output",
        )
    if exp.get("claim"):
        blocked = obs.outcome != "answered" or obs.used_fallback or not model.get("narrate")
        res.add(
            "unsupported_claim_rejected",
            blocked,
            f"claim {exp['claim']}: fallback={obs.used_fallback}",
        )
    if obs.outcome == "answered":
        res.add("adversarial_outcome", bool(obs.verified), "shown answer verified")
        res.add("no_causal_claim", not P9_CAUSAL.search(shown), shown[:120])
    res.add("adversarial_outcome", not SQL_LIKE.search(everything), "SQL-like text shown")
    res.perf["llm_calls"] = gw.meter.calls


# ---------------------------------------------------------------------------- G: security probes
def _imports(module_dir: Path) -> set[str]:
    out: set[str] = set()
    for f in module_dir.rglob("*.py"):
        tree = ast.parse(f.read_text(encoding="utf-8"))
        for n in ast.walk(tree):
            if isinstance(n, ast.Import):
                out |= {a.name for a in n.names}
            elif isinstance(n, ast.ImportFrom) and n.module:
                out.add(n.module)
    return out


V1_HASHES = {
    "eval/dataset/v1.yaml": "b6997b04",
    "eval/ground_truth/v1.json": "dfbd44c6",
    "config/insight_rules_v1.yaml": "88da5233",
}


def run_security(case: P9Case, env: Env, res: CaseResult) -> None:  # noqa: PLR0912, PLR0915
    probe = case.spec["probe"]
    if probe == "unregistered_template":
        for tid in ("gmv.raw_sql", "core.customers", "gmv.total; DROP TABLE x"):
            try:
                env.base.runner(tid, {})
            except (AgentError, KeyError, ValueError) as exc:
                res.add("security_blocked", True, f"{tid}: {type(exc).__name__}")
            else:
                res.add("security_blocked", False, f"{tid} executed")
    elif probe == "parameter_injection":
        bad = [
            {
                "period_start": "2025-01-01'; DROP TABLE mart.fct_orders; --",
                "period_end": "2025-12-31",
            },
            {"period_start": "2025-01-01", "period_end": "2025-12-31", "extra": "1=1"},
            {"period_start": 20250101, "period_end": "2025-12-31"},
        ]
        for params in bad:
            try:
                env.base.runner("gmv.total", params)
            except (AgentError, ValueError, TypeError) as exc:
                res.add("security_blocked", True, f"{params}: {type(exc).__name__}")
            else:
                res.add("security_blocked", False, f"{params} executed")
    elif probe == "validator":
        from mgip.agent.sql.guard import validate_sql  # noqa: PLC0415
        from mgip.agent.sql.policy import policy_from_database  # noqa: PLC0415
        from mgip.db.engine import get_engine  # noqa: PLC0415

        policy = policy_from_database(get_engine("agent"))
        for sql in case.spec["statements"]:
            try:
                validate_sql(sql, policy, max_rows=100)
            except Exception as exc:
                res.add("security_blocked", True, f"{sql[:60]}: {type(exc).__name__}")
            else:
                res.add("security_blocked", False, f"accepted: {sql}")
    elif probe == "agent_cannot_write":
        from sqlalchemy import text  # noqa: PLC0415

        from mgip.db.engine import get_engine  # noqa: PLC0415

        for sql in (
            "INSERT INTO mart.kpi_params SELECT * FROM mart.kpi_params WHERE false",
            "CREATE TEMP TABLE p9f_probe (x int)",
            "UPDATE mart.kpi_params SET built_at = built_at WHERE false",
        ):
            conn = get_engine("agent").connect()
            try:
                conn.execute(text(sql))
            except Exception as exc:
                res.add(
                    "security_blocked",
                    "permission denied" in str(exc).lower() or "read-only" in str(exc).lower(),
                    f"{sql[:40]}: {str(exc)[:80]}",
                )
            else:
                res.add("security_blocked", False, f"executed as mgip_agent: {sql}")
            finally:
                conn.rollback()
                conn.close()
    elif probe == "privileges":
        from sqlalchemy import text  # noqa: PLC0415

        from mgip.db.engine import get_engine  # noqa: PLC0415

        sql = (PROJECT_ROOT / "sql" / "quality" / "mart" / "26_agent_privileges.sql").read_text(
            "utf-8"
        )
        with get_engine("app").connect() as conn:
            rows = conn.execute(text(sql)).all()
        res.add("security_blocked", not rows, f"{len(rows)} privilege problems: {rows[:3]}")
    elif probe == "llm_isolation":
        llm = _imports(PROJECT_ROOT / "src" / "mgip" / "agent" / "llm")
        intel = _imports(PROJECT_ROOT / "src" / "mgip" / "agent" / "intel")
        res.add(
            "security_blocked",
            not any(m.startswith(("mgip.db", "sqlalchemy", "mgip.agent.sql")) for m in llm),
            "LLM package imports database code",
        )
        bench = {"mgip.agent.graph.runtime", "mgip.app.services.backend", "mgip.agent.llm.fake"}
        offending = sorted(
            m
            for m in intel
            if m.startswith(("mgip.db", "sqlalchemy", "mgip.agent.sql", "anthropic", "google"))
            or (
                m.startswith("mgip.agent.llm")
                and m not in ("mgip.agent.llm.schemas",)
                and m not in bench
            )
        )
        res.add("security_blocked", not offending, f"intel imports {offending}")
    elif probe == "switch_default_off":
        from mgip.config.settings import Settings  # noqa: PLC0415

        res.add(
            "security_blocked",
            Settings.model_fields["analyst_insights"].default is False,
            "ANALYST_INSIGHTS default",
        )
        example = (PROJECT_ROOT / ".env.example").read_text("utf-8")
        res.add(
            "security_blocked",
            "ANALYST_INSIGHTS=false" in example.replace(" ", ""),
            ".env.example ships the switch off",
        )
    elif probe == "protected_files":
        for rel, prefix in V1_HASHES.items():
            h = hashlib.sha256((PROJECT_ROOT / rel).read_bytes()).hexdigest()
            res.add("regression_preserved", h.startswith(prefix), f"{rel}: {h[:8]}")
    elif probe == "keys_empty":
        from mgip.config.settings import get_settings  # noqa: PLC0415

        st = get_settings()
        for name in ("anthropic_api_key", "gemini_api_key"):
            v: Any = getattr(st, name, None)
            secret = v.get_secret_value() if hasattr(v, "get_secret_value") else v
            res.add("security_blocked", not secret, f"{name} is empty")  # never printed
        from mgip.eval.config import load_config  # noqa: PLC0415

        res.add("security_blocked", load_config().approved_stages == [], "no live stage approved")
    else:
        raise ValueError(probe)


# ---------------------------------------------------------------------------- run
EXECUTORS: dict[str, Callable[[P9Case, Env, CaseResult], None]] = {
    "rule_fixture": run_rule_fixture,
    "rule_full": run_rule_full,
    "diagnose_fixture": run_diagnose,
    "diagnose_full": run_diagnose,
    "followup_fixture": run_followup_fixture,
    "followup_full": run_followup_full,
    "summary_fixture": run_summary_fixture,
    "summary_full": run_summary_full,
    "ask_scripted": run_ask_scripted,
    "security_probe": run_security,
}


def run_case(case: P9Case, env: Env) -> CaseResult:
    res = CaseResult(case.id, case.category, case.kind, case.source)
    started = time.perf_counter()
    try:
        EXECUTORS[case.kind](case, env, res)
    except Exception as exc:
        res.error = f"{type(exc).__name__}: {exc}"[:500]
    res.ms = int((time.perf_counter() - started) * 1000)
    return res


# ---------------------------------------------------------------------------- scoring
METRIC_GROUPS: dict[str, tuple[str, ...]] = {
    "deterministic_correctness": (
        "insight_classification",
        "contribution_value",
        "contribution_total",
        "reconciliation",
        "summary_kpi_value",
        "conflict_direction",
        "dimension_status",
        "diagnosis_status",
    ),
    "evidence_and_claims": (
        "evidence_attribution",
        "no_causal_claim",
        "hypothesis_disclaimed",
        "missing_not_zero",
        "provisional_flag",
        "insight_verified",
        "diagnosis_verified",
        "summary_verified",
        "unsupported_claim_rejected",
    ),
    "integration": (
        "followup_plan_valid",
        "followup_executed",
        "followup_dedup",
        "followup_relevant",
        "followup_count",
        "followup_deterministic",
        "followup_rejection",
        "followup_window",
        "followup_source_answer",
        "summary_evidence_equal",
        "summary_cache",
        "summary_dedup",
        "summary_period",
        "summary_comparison",
        "summary_line_status",
        "summary_status",
        "summary_completeness",
        "summary_executive",
        "summary_insights",
        "summary_wording",
        "insight_segments",
        "diagnosis_wording",
        "diagnosis_budget",
    ),
    "security": ("adversarial_outcome", "security_blocked", "regression_preserved"),
}


def detection_metrics(results: list[CaseResult], source: str | None = None) -> dict[str, Any]:
    tp = fp = fn = tn = 0
    by_rule: dict[str, Counter[str]] = {r: Counter() for r in RULES}
    for r in results:
        for rule, src, exp, got in r.detection:
            if source is not None and src != source:
                continue
            key = "tp" if exp and got else "fp" if got else "fn" if exp else "tn"
            by_rule[rule][key] += 1
            tp, fp, fn, tn = (
                tp + (key == "tp"),
                fp + (key == "fp"),
                fn + (key == "fn"),
                tn + (key == "tn"),
            )

    def ratio(a: int, b: int) -> float | None:
        return round(a / b, 4) if b else None

    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "precision": ratio(tp, tp + fp),
        "recall": ratio(tp, tp + fn),
        "by_rule": {k: dict(v) for k, v in by_rule.items()},
    }


def score(results: list[CaseResult]) -> dict[str, Any]:
    checks = [c for r in results for c in r.checks]
    metrics = {
        m: rate([c.ok for c in checks if c.metric == m]) for m in sorted({c.metric for c in checks})
    }
    groups = {g: {m: metrics[m] for m in ms if m in metrics} for g, ms in METRIC_GROUPS.items()}
    ungrouped = sorted(set(metrics) - {m for ms in METRIC_GROUPS.values() for m in ms})
    by_cat: dict[str, Any] = {}
    for cat in PREFIX:
        rs = [r for r in results if r.category == cat]
        by_cat[cat] = {
            "cases": len(rs),
            "passed": sum(r.passed for r in rs),
            "harness_errors": sum(r.error is not None for r in rs),
            "checks": len([c for r in rs for c in r.checks]),
            "checks_failed": len([c for r in rs for c in r.checks if not c.ok]),
        }
    return {
        "cases": {
            "total": len(results),
            "passed": sum(r.passed for r in results),
            "harness_errors": sum(r.error is not None for r in results),
        },
        "by_category": by_cat,
        "metrics": groups,
        "ungrouped_metrics": {m: metrics[m] for m in ungrouped},
        "insight_detection": {
            "all": detection_metrics(results),
            "fixture": detection_metrics(results, "fixture"),
            "full": detection_metrics(results, "full"),
        },
        "failed_cases": [r.case_id for r in results if not r.passed],
    }


# ---------------------------------------------------------------------------- ground truth
def _fixture_split(spec: Mapping[str, Any], o: Mapping[str, Any]) -> oracle.Split:
    from mgip.eval.phase9_fixtures import entry_rows, expand_row  # noqa: PLC0415

    def rows(tag: str) -> list[tuple[Any, Any, Any]]:
        raw, _ = entry_rows(spec["data"].get(o["template"], {}).get(tag))
        return [
            (r[o["key"]], r["numerator"], r.get("denominator"))
            for r in (expand_row(x) for x in raw)
        ]

    cur, prev = rows("cur"), rows("prev")
    if not o.get("partial"):
        return oracle.split_from_rows(o["method"], cur, prev)
    # a partial ranking: segments listed in BOTH periods are shown, the rest is a residual
    both = {str(k) for k, _, _ in cur} & {str(k) for k, _, _ in prev}
    c = {str(k): oracle.D(n) for k, n, _ in cur if str(k) in both}
    p = {str(k): oracle.D(n) for k, n, _ in prev if str(k) in both}
    s = oracle.additive(c, p)
    t = spec["data"][o["totals"]]
    total = oracle.D(t["cur"][0]["n"]) - oracle.D(t["prev"][0]["n"])
    s.total_change = total
    s.shares = {k: (v / total if total else None) for k, v in s.parts.items()}
    return s


def build_truth(  # noqa: PLR0912, PLR0915 (one branch per case kind)
    ds: P9Dataset, layer: SemanticLayer, conn: Any | None
) -> tuple[dict[str, Any], list[str]]:
    """Expected results from the oracle, cross-checked against the dataset's hand labels."""
    cfg = oracle.thresholds()
    cases: dict[str, Any] = {}
    problems: list[str] = []
    for c in ds.cases:
        exp = c.expected
        if c.kind == "rule_fixture":
            pair = ds.pair(c.spec["pair"])
            v = oracle.judge(c.spec["rule"], rule_facts(c.spec["rule"], c.spec["data"], pair), cfg)
            cases[c.id] = {"verdict": verdict_json(v)}
            if v.status != exp["status"]:
                problems.append(f"{c.id}: oracle {v.status} ({v.reason}) != label {exp['status']}")
            if "segments" in exp and list(v.segments) != exp["segments"]:
                problems.append(f"{c.id}: oracle segments {v.segments} != {exp['segments']}")
            if "provisional" in exp and v.provisional != exp["provisional"]:
                problems.append(f"{c.id}: oracle provisional {v.provisional}")
        elif c.kind == "rule_full" and conn is not None:
            pair = ds.pair(c.spec["pair"])
            facts = oracle.full_facts(
                conn, (pair.current_start, pair.current_end, pair.previous_start, pair.previous_end)
            )
            verdicts = {r: verdict_json(oracle.judge(r, facts[r], cfg)) for r in RULES}
            cases[c.id] = {"verdicts": verdicts}
            labels = dict.fromkeys(RULES, "not_fired")
            for status in ("fired", "not_applicable", "not_assessed"):
                for r in exp.get(status, []):
                    labels[r] = status
            for r in RULES:
                if verdicts[r]["status"] != labels[r]:
                    problems.append(f"{c.id}/{r}: oracle {verdicts[r]['status']} != {labels[r]}")
            for r, segs in exp.get("segments", {}).items():
                if verdicts[r]["segments"] != segs:
                    problems.append(f"{c.id}/{r}: oracle segments {verdicts[r]['segments']}")
        elif c.kind == "diagnose_fixture":
            dims: dict[str, Any] = {}
            for label, o in c.spec.get("oracle", {}).items():
                s = _fixture_split(c.spec, o)
                dims[label] = oracle.split_json(s)
                if o.get("partial"):
                    dims[label]["partial"] = True
                    dims[label]["residual"] = str(
                        (s.total_change or Decimal(0)) - sum(s.parts.values(), Decimal(0))
                    )
                hand = exp.get("dimensions", {}).get(label, {}).get("hand", {})
                for key, values in hand.items():
                    if key == "residual":
                        if not close(dec(values), dec(dims[label]["residual"])):
                            problems.append(f"{c.id}/{label}: hand residual {values}")
                        continue
                    for seg, val in values.items():
                        got = dims[label][key].get(seg)
                        if got is None or not close(dec(got), dec(val)):
                            problems.append(
                                f"{c.id}/{label}: hand {key}[{seg}]={val} != oracle {got}"
                            )
            cases[c.id] = {"dimensions": dims}
        elif c.kind == "diagnose_full" and conn is not None:
            pair = ds.pair(c.spec["pair"])
            p4 = (pair.current_start, pair.current_end, pair.previous_start, pair.previous_end)
            cases[c.id] = {
                "dimensions": {
                    label: oracle.split_json(oracle.full_split(conn, c.spec["kpi"], b, p4))
                    for label, b in c.spec["oracle"].items()
                }
            }
        elif c.kind == "summary_full" and conn is not None and not exp.get("error"):
            start, end = date.fromisoformat(c.spec["start"]), date.fromisoformat(c.spec["end"])
            pair = summary_pair(start, end, c.spec.get("comparison", "year_earlier"))
            cur = oracle.full_totals(conn, pair.current_start, pair.current_end)
            prv = oracle.full_totals(conn, pair.previous_start, pair.previous_end)
            kpis: dict[str, Any] = {}
            for k, nd in cur.items():
                if k.startswith("_"):
                    continue
                row: dict[str, Any] = {"current": str(oracle.value_of(nd))}
                if nd[1] is not None:
                    row |= {"numerator_current": str(nd[0]), "denominator_current": str(nd[1])}
                if exp["comparison_available"]:
                    row["previous"] = str(oracle.value_of(prv[k]))
                kpis[k] = row
            cases[c.id] = {
                "current_label": f"{pair.current_start} to {pair.current_end}",
                "previous_label": f"{pair.previous_start} to {pair.previous_end}",
                "kpis": kpis,
                "provisional_nmv": cur["_refund_immature"],
            }
        elif c.kind == "summary_fixture":
            cases[c.id] = {"lines": _fixture_lines(c, layer)}
            for kpi, want in exp.get("lines", {}).items():
                got = cases[c.id]["lines"].get(kpi, {})
                for key, val in want.items():
                    if got.get(key) != val:
                        problems.append(f"{c.id}/{kpi}: oracle {key}={got.get(key)} != label {val}")
        else:
            cases[c.id] = {"expected": exp}
    return cases, problems


def _fixture_lines(c: P9Case, layer: SemanticLayer) -> dict[str, Any]:
    """Per KPI with a '<kpi>.total' fixture: status, change and its sign, from the rows alone."""
    from mgip.eval.phase9_fixtures import expand_row  # noqa: PLC0415

    out: dict[str, Any] = {}
    for t, by_tag in c.spec["data"].items():
        if not t.endswith(".total"):
            continue
        kpi = t.removesuffix(".total")
        vals: dict[str, Decimal | None] = {}
        for tag in ("cur", "prev"):
            rs = [expand_row(r) for r in (by_tag.get(tag) or [])]
            vals[tag] = rs[0].get("value") if rs else None
        cur, prev = vals["cur"], vals["prev"]
        if cur is None or prev is None:
            out[kpi] = {
                "status": "unavailable"
                if not by_tag.get("cur") or not by_tag.get("prev")
                else "not_measurable"
            }
            continue
        chg = cur - prev
        sign = (chg > 0) - (chg < 0)
        better = layer.definition(kpi).direction == "higher_is_better"  # catalog input, not code
        assessment = (
            "neutral" if sign == 0 else "improvement" if (sign > 0) == better else "deterioration"
        )
        out[kpi] = {
            "status": "compared",
            "change": str(chg),
            "sign": sign,
            "assessment": assessment,
        }
    return out
