"""Phase 9C root-cause exploration: hand-computed fixtures through the real resolver, the existing
explain_change and the unchanged verifier (no database, no LLM)."""

from __future__ import annotations

import ast
from datetime import date
from decimal import Decimal
from pathlib import Path
from typing import Any

import pytest

from mgip.agent.compose import EXACT
from mgip.agent.errors import AgentError, ErrorCode
from mgip.agent.graph.intent import Plan, resolve
from mgip.agent.intel.config import default_insight_config
from mgip.agent.intel.diagnose import SUPPORTED_KPIS, Diagnoser, dimensions_for
from mgip.agent.intel.engine import InsightEngine
from mgip.agent.intel.execution import CachedRunner
from mgip.agent.intel.model import DiagnosticReport, PeriodPair
from mgip.agent.semantic.service import TemplateResult
from mgip.agent.verify import PLACEHOLDER, render
from tests.unit.agent.analysis_fixtures import layer, result
from tests.unit.app.fakes import FakeRunner

PAIR = PeriodPair.year_on_year(date(2025, 1, 1), date(2025, 12, 31))
D = Decimal
Rows = list[dict[str, Any]]


class TableRunner:
    """Answers each template call with the rows given for its year (from the period parameter)."""

    def __init__(self, table: dict[str, dict[int, Rows]], fail: set[str] | None = None) -> None:
        self.table, self.fail, self.calls = table, fail or set(), []  # type: ignore[var-annotated]
        self.fallback = FakeRunner()

    def __call__(self, template_id: str, params: dict[str, Any]) -> TemplateResult:
        self.calls.append(template_id)
        if template_id in self.fail:
            raise AgentError(ErrorCode.E_DB_TIMEOUT, "timeout")
        start = params.get("period_start") or params.get("month_from")
        year = int(str(start)[:4])
        if template_id not in self.table:
            return self.fallback(template_id, params)
        return result(template_id, self.table[template_id].get(year, []), params)


def tot(value: Any, den: Any = None) -> Rows:
    v = D(str(value))
    return [{"numerator": v, "denominator": None if den is None else D(den),
             "value": v if den is None else v / D(den)}]  # fmt: skip


def seg(key: str, rows: dict[str, Any], rate: bool = False) -> Rows:
    out = []
    for k, v in rows.items():
        if rate:
            n, d = (None, None) if v is None else (D(str(v[0])), D(str(v[1])))
            out.append({key: k, "numerator": n, "denominator": d,
                        "value": None if n is None else n / d})  # fmt: skip
        else:
            out.append({key: k, "numerator": D(str(v)), "denominator": None, "value": D(str(v))})
    return out


def gmv_table(cur: dict[str, Any], prev: dict[str, Any]) -> dict[str, dict[int, Rows]]:
    return {
        "gmv.total": {2025: tot(sum(cur.values())), 2024: tot(sum(prev.values()))},
        "gmv.by_top_category": {2025: seg("top_category", cur), 2024: seg("top_category", prev)},
    }


def diagnose(kpi: str, runner: Any, **kw: Any) -> DiagnosticReport:
    return Diagnoser(layer()).diagnose(kpi, PAIR, runner, **kw)


def dim(report: DiagnosticReport, label: str) -> Any:
    return next(d for d in report.dimensions if d.label == label)


def value(report: DiagnosticReport, ev_id: str | None) -> Decimal | None:
    assert ev_id is not None
    return report.bundle.items[ev_id].value


# ---------------------------------------------------------------------------- scope
def test_supported_dimensions_follow_the_catalog_and_the_design_matrix() -> None:
    expected = {
        "gmv": ["product category", "seller"], "nmv": ["product category", "seller"],
        "net_revenue": ["product category", "seller"], "take_rate": ["product category"],
        "gross_margin_rate": ["product category"], "return_rate": ["product category"],
        "on_time_delivery_rate": ["carrier", "shipping method"],
        "avg_delivery_days": ["carrier", "shipping method"],
        "cancellation_rate": ["cancellation reason"], "order_count": ["order status"],
        "session_conversion_rate": ["session channel", "device type", "landing page type",
                                    "visitor type"],
        "cart_abandonment_rate": ["session channel", "device type", "landing page type",
                                  "visitor type"],
    }  # fmt: skip
    for kpi in SUPPORTED_KPIS:
        plans = dimensions_for(kpi, layer())
        assert [p.label for p in plans if p.skip is None] == expected[kpi], kpi
        skipped = [p.label for p in plans if p.skip is not None]
        assert skipped == (["seller"] if kpi in ("take_rate", "gross_margin_rate", "return_rate",
                                                 "on_time_delivery_rate") else []), kpi  # fmt: skip


@pytest.mark.parametrize(
    "kpi", ["aov", "cohort_retention_rate", "repeat_purchase_rate_90d", "customer_nmv_12m",
            "seller_defect_rate", "nps"],
)  # fmt: skip
def test_unsupported_kpis_run_no_query(kpi: str) -> None:
    runner = TableRunner({})
    r = diagnose(kpi, runner)
    assert r.status == "unsupported" and r.reason and runner.calls == [] and r.dimensions == []


def test_every_planned_call_is_an_approved_template_through_the_resolver() -> None:
    runner = CachedRunner(FakeRunner(), layer().templates)
    for kpi in SUPPORTED_KPIS:
        diagnose(kpi, runner, require_material=False)
    assert runner.calls > 0 and runner.failures == 0
    for t, _ in runner._cache:
        assert t in layer().templates


# ---------------------------------------------------------------------------- sums
def test_additive_split_separates_ranks_and_reconciles() -> None:
    r = diagnose("gmv", TableRunner(gmv_table({"a": 500, "b": 300, "c": 150},
                                              {"a": 300, "b": 350, "c": 100})))  # fmt: skip
    assert r.status == "diagnosed" and r.material is True
    d = dim(r, "product category")
    assert d.method == "additive" and d.reconciliation_difference == "0"
    assert [c.subject for c in d.positives] == ["a", "c"] and [c.subject for c in d.negatives] == [
        "b"
    ]
    assert value(r, d.positive_sum_id) == 250 and value(r, d.negative_sum_id) == -50
    assert value(r, d.total_change_id) == 200 and d.offsetting
    shares = [value(r, c.share_id) for c in d.positives + d.negatives]
    assert sum(shares) == 1  # complete additive split: shares of the net change add up to one
    assert shares[0] == D("1")  # a: +200 of +200 (b's -50 offsets c's +50)
    text = [render(s.text, r.bundle) for s in d.statements]
    assert text[0].startswith("By product category, a accounted for +$200.00")
    assert any("b moved against the net change" in t for t in text)


def test_zero_net_change_keeps_shares_undefined() -> None:
    r = diagnose("gmv", TableRunner(gmv_table({"a": 400, "b": 200}, {"a": 300, "b": 300})),
                 require_material=False)  # fmt: skip
    d = dim(r, "product category")
    assert value(r, d.total_change_id) == 0
    assert all(c.share_id is None for c in d.positives + d.negatives)
    assert any("shares of the change are undefined" in x for x in d.limitations)
    assert not any("of the net change" in s.text for s in d.statements)
    assert d.verification is not None and d.verification.ok


def test_segments_that_do_not_add_up_to_the_headline_are_disclosed() -> None:
    # Phase 9F finding (P9-B09): headline GMV +150, but the categories add up to +100. The split
    # reconciles to its own segments; the gap to the headline must be stated as a limitation.
    table = gmv_table({"a": 800, "b": 300}, {"a": 600, "b": 400})
    table["gmv.total"] = {2025: tot(1150), 2024: tot(1000)}
    r = diagnose("gmv", TableRunner(table))
    d = dim(r, "product category")
    assert value(r, d.total_change_id) == 100 and D(d.reconciliation_difference or "1") == 0
    assert any("do not add up exactly to the headline value" in x for x in d.limitations)
    gmv = gmv_table({"a": 800, "b": 350}, {"a": 600, "b": 400})  # segments = headline
    ok = dim(diagnose("gmv", TableRunner(gmv)), "product category")
    assert not any("headline value" in x for x in ok.limitations)


def test_a_segment_in_one_period_only_is_reported_not_zero_filled_silently() -> None:
    r = diagnose("gmv", TableRunner(gmv_table({"a": 500, "new": 100}, {"a": 400})))
    d = dim(r, "product category")
    assert d.one_period_segments == ("new",)
    assert any("one period only" in x for x in d.limitations)


def test_partial_seller_ranking_shows_a_residual_that_reconciles() -> None:
    def sellers(vals: list[int]) -> Rows:
        return [{"seller_id": 100 + i, "seller_name": f"S{i}", "numerator": D(v),
                 "denominator": None, "value": D(v), "sellers_in_scope": 50}
                for i, v in enumerate(vals)]  # fmt: skip

    table = gmv_table({"a": 1100}, {"a": 1000})
    table["gmv.by_seller"] = {2025: sellers([300, 200, 100]), 2024: sellers([250, 220, 100])}
    r = diagnose("gmv", TableRunner(table))
    d = dim(r, "seller")
    assert d.residual_id is not None and d.reconciliation_difference == "0"
    parts = [value(r, c.change_id) for c in d.positives + d.negatives] + [value(r, d.residual_id)]
    assert sum(p for p in parts if p is not None) == value(r, d.total_change_id) == 100
    assert any("all other sellers" in x for x in d.limitations)


# ---------------------------------------------------------------------------- rates
def _pooled(rows: dict[str, Any]) -> dict[str, Any]:
    known = [v for v in rows.values() if v is not None]
    return {"std": (sum(v[0] for v in known), sum(v[1] for v in known))}


def otd(cur: dict[str, Any], prev: dict[str, Any], tot_cur: Any, tot_prev: Any) -> Any:
    return TableRunner({
        "on_time_delivery_rate.total": {2025: tot(*tot_cur), 2024: tot(*tot_prev)},
        "on_time_delivery_rate.by_carrier": {2025: seg("carrier", cur, rate=True),
                                             2024: seg("carrier", prev, rate=True)},
        "on_time_delivery_rate.by_shipping_method": {
            2025: seg("shipping_method", _pooled(cur), rate=True),
            2024: seg("shipping_method", _pooled(prev), rate=True)},
    })  # fmt: skip


def test_rate_split_keeps_own_rate_and_volume_mix_effects_and_reconciles() -> None:
    # a: 90 % -> 80 % (own rate down); volume shifts from a to b (b steady at 95 %)
    r = diagnose("on_time_delivery_rate",
                 otd({"a": (400, 500), "b": (950, 1000)}, {"a": (900, 1000), "b": (475, 500)},
                     (1350, 1500), (1375, 1500)), require_material=False)  # fmt: skip
    d = dim(r, "carrier")
    assert d.method == "rate_mix"
    for c in d.positives + d.negatives:
        assert c.rate_id is not None and c.mix_id is not None
        assert abs(value(r, c.rate_id) + value(r, c.mix_id) - value(r, c.change_id)) <= EXACT
    total = value(r, d.total_change_id)
    assert abs(value(r, d.rate_sum_id) + value(r, d.mix_sum_id) - total) <= EXACT
    assert abs(D(d.reconciliation_difference) if d.reconciliation_difference else 0) <= EXACT


def test_small_segments_are_flagged_and_unmeasurable_segments_block_the_split() -> None:
    small = diagnose("on_time_delivery_rate",
                     otd({"a": (80, 100), "b": (950, 1000)}, {"a": (90, 100), "b": (900, 1000)},
                         (1030, 1100), (990, 1100)), require_material=False)  # fmt: skip
    assert dim(small, "carrier").small_segments == ("a",)
    blocked = diagnose("on_time_delivery_rate",
                       otd({"a": None, "b": (950, 1000)}, {"a": None, "b": (900, 1000)},
                           (950, 1000), (900, 1000)), require_material=False)  # fmt: skip
    d = dim(blocked, "carrier")
    assert d.status == "not_decomposable" and "suppressed or not measurable" in d.reason


def test_rate_headline_below_its_population_minimum_is_not_assessed() -> None:
    r = diagnose("on_time_delivery_rate",
                 otd({"a": (80, 100)}, {"a": (90, 100)}, (80, 100), (90, 100)))  # fmt: skip
    assert r.status == "not_assessed" and "population" in r.reason and r.dimensions == []


# ---------------------------------------------------------------------------- gating, failures
def test_an_immaterial_change_runs_no_breakdown_queries() -> None:
    runner = TableRunner(gmv_table({"a": 1010}, {"a": 1000}))  # +1 %
    r = diagnose("gmv", runner)
    assert r.status == "no_material_change" and runner.calls == ["gmv.total", "gmv.total"]
    assert r.dimensions == [] and r.verification is not None and r.verification.ok


def test_missing_period_is_not_assessed_and_empty_breakdowns_are_not_decomposed() -> None:
    missing = TableRunner({"gmv.total": {2025: tot(100)}})
    assert diagnose("gmv", missing).status == "not_assessed"
    table = gmv_table({"a": 500}, {"a": 300})
    table["gmv.by_top_category"][2024] = []
    d = dim(diagnose("gmv", TableRunner(table)), "product category")
    assert d.status == "not_decomposable" and "not zero" in d.reason


def test_a_failed_query_is_a_failed_dimension_never_a_finding() -> None:
    runner = TableRunner(gmv_table({"a": 500}, {"a": 300}), fail={"gmv.by_top_category"})
    r = diagnose("gmv", runner)
    d = dim(r, "product category")
    assert d.status == "failed" and "query failed" in d.reason and d.statements == ()


def test_session_breakdowns_need_whole_calendar_months() -> None:
    odd = PeriodPair(date(2025, 1, 15), date(2025, 3, 14), date(2024, 1, 15), date(2024, 3, 14))
    r = Diagnoser(layer()).diagnose("session_conversion_rate", odd, FakeRunner(),
                                    require_material=False)  # fmt: skip
    assert {d.status for d in r.dimensions} == {"not_decomposable"}
    assert all("whole calendar months" in d.reason for d in r.dimensions)


def test_dimension_and_call_budgets_are_enforced() -> None:
    cfg = default_insight_config().model_copy(
        update={"diagnostics": default_insight_config().diagnostics.model_copy(
            update={"max_dimensions": 2, "max_template_calls": 6})}
    )  # fmt: skip
    runner = CachedRunner(FakeRunner(), layer().templates)
    r = Diagnoser(layer(), cfg).diagnose("session_conversion_rate", PAIR, runner,
                                         require_material=False)  # fmt: skip
    statuses = [d.status for d in r.dimensions]
    assert statuses.count("decomposed") == 2 and statuses.count("not_examined") == 2
    assert r.template_calls <= 6


# ---------------------------------------------------------------------------- evidence, output
def test_evidence_integrity_verification_and_reproducibility() -> None:
    def run() -> DiagnosticReport:
        return diagnose("gmv", TableRunner(gmv_table({"a": 500, "b": 300, "c": 150},
                                                     {"a": 300, "b": 350, "c": 100})))  # fmt: skip

    a, b = run(), run()
    assert a.to_markdown() == b.to_markdown()
    assert [d.statements for d in a.dimensions] == [d.statements for d in b.dimensions]
    for d in a.decomposed:
        assert d.verification is not None and d.verification.ok
        for s in d.statements:
            for m in PLACEHOLDER.finditer(s.text):
                assert m.group(1) in a.bundle.items
    for ev in a.bundle.items.values():
        assert set(ev.inputs) <= set(a.bundle.items)  # every derived value is traceable
        assert set(ev.template_ids) <= set(layer().templates)
    md = a.to_markdown()
    assert a.bundle.disclaimer in md and "not why it occurred" in md and "{{" not in md
    for i in a.investigations:
        assert isinstance(resolve(i.proposal, layer()), Plan)


def test_diagnosis_attaches_to_a_fired_insight_only_when_a_dimension_decomposed() -> None:
    from tests.unit.intel.test_insight_engine import scripted_runner  # noqa: PLC0415

    report = InsightEngine(layer()).run(PAIR, scripted_runner(), ("I04",), diagnose=True)
    (ins,) = report.insights
    assert ins.diagnosis is not None and ins.diagnosis.kpi == "on_time_delivery_rate"
    assert ins.diagnosis.decomposed and ins.diagnosis.bundle is not report.bundle
    plain = InsightEngine(layer()).run(PAIR, scripted_runner(), ("I04",))
    assert plain.insights[0].diagnosis is None
    # I04 fires, but no dimension can be decomposed: nothing is attached (no forced diagnosis)
    carriers = {
        2025: seg("carrier", {"carrier_a": (870, 1000), "carrier_z": None}, rate=True),
        2024: seg("carrier", {"carrier_a": (900, 1000), "carrier_z": None}, rate=True),
    }
    blocked = InsightEngine(layer()).run(
        PAIR,
        TableRunner({"on_time_delivery_rate.by_carrier": carriers},
                    fail={"on_time_delivery_rate.by_shipping_method"}),
        ("I04",), diagnose=True,
    )  # fmt: skip
    (ins,) = blocked.insights
    assert ins.segments == ("carrier_a",) and ins.diagnosis is None


# ---------------------------------------------------------------------------- isolation
INTEL = Path(__file__).resolve().parents[3] / "src" / "mgip" / "agent" / "intel"
FORBIDDEN = ("sqlalchemy", "psycopg", "anthropic", "google", "streamlit", "httpx", "mgip.db",
             "mgip.agent.sql", "mgip.agent.llm.anthropic", "mgip.agent.llm.gemini",
             "mgip.agent.llm.base", "mgip.app")  # fmt: skip


@pytest.mark.parametrize("module", ["diagnose", "execution"])
def test_new_modules_import_no_database_sql_provider_or_ui_code(module: str) -> None:
    tree = ast.parse((INTEL / f"{module}.py").read_text(encoding="utf-8"))
    names = [a.name for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names]
    names += [n.module or "" for n in ast.walk(tree) if isinstance(n, ast.ImportFrom)]
    assert not [n for n in names if n.startswith(FORBIDDEN)]
