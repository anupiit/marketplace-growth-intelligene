"""Phase 9F evaluation harness: the independent oracle, the fixture runner, the dataset and its
ground truth, and a database-free run of every fixture case. No database, no language model."""

from __future__ import annotations

import hashlib
import json
from datetime import date
from decimal import Decimal

import pytest

from mgip.agent.intel.model import PeriodPair
from mgip.agent.semantic.catalog import get_semantic_layer
from mgip.config.settings import PROJECT_ROOT
from mgip.eval import phase9 as p9
from mgip.eval import phase9_oracle as oracle
from mgip.eval.phase9_fixtures import FixtureRunner, entry_rows, expand_row

Y25 = PeriodPair.year_on_year(date(2025, 1, 1), date(2025, 12, 31))
D = Decimal


# ---------------------------------------------------------------------------- oracle formulas
def test_rate_mix_midpoint_split_matches_hand_values_and_reconciles() -> None:
    # A: 90 % -> 90 %, weight 2/3 -> 1/3; B: 80 % -> 80 %, weight 1/3 -> 2/3 (mix only)
    s = oracle.rate_mix({"A": (D(450), D(500)), "B": (D(800), D(1000))},
                        {"A": (D(900), D(1000)), "B": (D(400), D(500))})  # fmt: skip
    assert abs(s.mix["A"] - D("-0.3")) < D("1e-50")
    assert abs(s.mix["B"] - D(4) / D(15)) < D("1e-25")
    assert s.rate == {"A": 0, "B": 0}
    assert s.reconciliation is not None and abs(s.reconciliation) < D("1e-50")


def test_rate_mix_segment_in_one_period_contributes_through_mix_only() -> None:
    s = oracle.rate_mix({"A": (D(850), D(1000)), "C": (D(400), D(500))}, {"A": (D(900), D(1000))})
    assert s.rate["C"] == 0 and abs(s.mix["C"] - D(4) / D(15)) < D("1e-25")
    assert abs(s.parts["A"] + D(1) / D(3)) < D("1e-25")


def test_additive_zero_total_leaves_shares_undefined() -> None:
    s = oracle.additive({"A": D(600), "B": D(400)}, {"A": D(500), "B": D(500)})
    assert s.total_change == 0 and s.parts == {"A": 100, "B": -100}
    assert s.shares == {"A": None, "B": None}


def test_shared_denominator_split() -> None:
    s = oracle.shared_denominator({"a": D(200), "b": D(100)}, {"a": D(300), "b": D(200)},
                                  D(10000), D(10000))  # fmt: skip
    assert s.parts == {"a": D("-0.01"), "b": D("-0.01")} and s.shares["a"] == D("0.5")


@pytest.mark.parametrize(("nmv_cur", "status"), [("950", "fired"), ("950.01", "not_fired")])
def test_rule_oracle_i01_boundary_is_inclusive(nmv_cur: str, status: str) -> None:
    facts = {"gmv_cur": D(1000), "gmv_prev": D(1000), "nmv_cur": D(nmv_cur), "nmv_prev": D(1000)}
    assert oracle.judge("I01", facts).status == status


def test_rule_oracle_segments_skip_small_and_undefined_segments() -> None:
    p = (date(2025, 1, 1), date(2025, 12, 31), date(2024, 1, 1), date(2024, 12, 31))
    facts = {"pair": p, "seg_cur": {"a": (D(100), D(190)), "b": (D(0), D(0))},
             "seg_prev": {"a": (D(150), D(190)), "b": (D(10), D(300))}}  # fmt: skip
    assert oracle.judge("I04", facts).status == "not_assessed"
    month = (date(2025, 11, 1), date(2025, 11, 30), date(2024, 11, 1), date(2024, 11, 30))
    assert oracle.judge("I04", {**facts, "pair": month}).status == "not_applicable"


# ---------------------------------------------------------------------------- fixture runner
def test_fixture_runner_returns_zero_rows_for_missing_data_never_zero() -> None:
    layer = get_semantic_layer()
    run = FixtureRunner(layer, Y25, {"gmv.total": {"cur": [{"n": 1000}]}})
    cur = run("gmv.total", {"period_start": "2025-01-01", "period_end": "2025-12-31"})
    prev = run("gmv.total", {"period_start": "2024-01-01", "period_end": "2024-12-31"})
    assert cur.metadata["row_count"] == 1 and cur.records()[0]["value"] == D(1000)
    assert prev.metadata["row_count"] == 0
    assert run.calls == [("gmv.total", "cur"), ("gmv.total", "prev")]


def test_fixture_rows_rates_amounts_and_seller_shorthand() -> None:
    assert expand_row({"n": 1, "d": 4})["value"] == D("0.25")
    assert expand_row({"n": 0, "d": 0})["value"] is None  # undefined, not zero
    assert expand_row({"n": "950.01"})["value"] == D("950.01")
    rows, truncated = entry_rows({"sellers": [[60, 2], [20, 1]], "scope": 30})
    assert [r["n"] for r in rows] == [60, 60, 20] and rows[0]["sellers_in_scope"] == 30
    assert not truncated and entry_rows({"rows": [], "truncated": True})[1] is True


# ---------------------------------------------------------------------------- dataset + truth
def test_dataset_is_valid_and_versioned() -> None:
    ds = p9.load()
    assert ds.version == 1 and not p9.validate(ds, get_semantic_layer())
    cats = {c.category for c in ds.cases}
    assert cats == set(p9.PREFIX)
    ids = [c.id for c in ds.cases]
    assert len(ids) == len(set(ids))


def test_ground_truth_matches_the_dataset_and_the_fixture_oracle() -> None:
    ds = p9.load()
    gt = json.loads(p9.GROUND_TRUTH.read_text("utf-8"))
    assert gt["dataset_sha256"] == ds.sha256 and set(gt["cases"]) == {c.id for c in ds.cases}
    cases, problems = p9.build_truth(ds, get_semantic_layer(), None)  # fixtures only, no DB
    assert not problems
    for cid, want in cases.items():
        if "verdict" in want or "dimensions" in want or "lines" in want:
            assert json.loads(json.dumps(want, default=str)) == gt["cases"][cid], cid


def test_original_evaluation_files_are_unchanged() -> None:
    for rel, prefix in p9.V1_HASHES.items():
        assert hashlib.sha256((PROJECT_ROOT / rel).read_bytes()).hexdigest().startswith(prefix)


# ---------------------------------------------------------------------------- the fixture suite
def test_every_fixture_case_passes_offline() -> None:
    ds = p9.load()
    truth = json.loads(p9.GROUND_TRUTH.read_text("utf-8"))
    env = p9.Env(layer=get_semantic_layer(), ds=ds, truth=truth)
    results = [p9.run_case(c, env) for c in ds.cases if c.source == "fixture"]
    failed = {r.case_id: r.error or [c.detail for c in r.checks if not c.ok][:3]
              for r in results if not r.passed}  # fmt: skip
    assert not failed, failed
    assert sum(len(r.checks) for r in results) > 1000


def test_the_suite_detects_mutated_thresholds() -> None:
    from mgip.eval.phase9_suite import sensitivity  # noqa: PLC0415

    ds = p9.load()
    truth = json.loads(p9.GROUND_TRUTH.read_text("utf-8"))
    env = p9.Env(layer=get_semantic_layer(), ds=ds, truth=truth)
    out = sensitivity(env)
    assert all(v["detected"] for v in out.values()), out
