"""Phase 6: the Power BI project generator (no database, no Power BI Desktop needed)."""

from __future__ import annotations

import json
import re
import sys

import pytest
import yaml

from mgip.config.settings import PROJECT_ROOT

BUILD = PROJECT_ROOT / "powerbi" / "build"
sys.path.insert(0, str(BUILD))
import build_pbip as b  # noqa: E402
import report_spec as rs  # noqa: E402
from model_spec import MODEL  # noqa: E402

MODEL_JSON = b.build_model()


def test_model_structure_is_consistent() -> None:
    assert b.check_model(MODEL_JSON) == []


def test_every_visual_field_exists_in_the_model() -> None:
    assert b.check_report(b.build_report(), MODEL_JSON) == []


@pytest.mark.skipif(
    not (BUILD / "schemas").is_dir(), reason="run powerbi/build/fetch_schemas.py first"
)
def test_report_files_are_valid_against_official_schemas() -> None:
    assert b.validate(b.build_report(), b.registry()) == []


def test_sources_are_mart_only_and_no_truth() -> None:
    for t in MODEL_JSON["model"]["tables"]:
        src = t["partitions"][0]["source"]
        if src["type"] != "m":
            continue
        m = "\n".join(src["expression"])
        assert 'Schema = "mart"' in m, t["name"]
        assert not re.search(r'Schema = "(core|ops)"|_truth', m), t["name"]
        assert "PostgreSQL.Database(PgServer, PgDatabase)" in m


def test_no_credentials_in_generated_artifacts() -> None:
    text_ = json.dumps(MODEL_JSON) + json.dumps({str(k): v for k, v in b.build_report().items()})
    assert not re.search(r"password|pwd\s*=|user id\s*=|secret|api[_-]?key", text_, re.IGNORECASE)


def test_explicit_measures_only_and_documented() -> None:
    assert MODEL_JSON["model"]["discourageImplicitMeasures"] is True
    for ms in MODEL.measures:
        assert ms.description, ms.name
    numeric = [
        ms
        for ms in MODEL.measures
        if ms.folder != "9 Labels"
        and not ms.name.endswith(("Subtitle", "Label", "Text"))
        and ms.name
        not in {
            "Session Filter Not Applicable",
            "Reconciliation Status",
            "Seller Risk Tier",
            "Seller ML Status",
            "Seller Prediction Snapshot",
            "Seller Model Version",
            "Customer Segment Label",
            "Customer Churn State Label",
        }
    ]
    assert all(ms.fmt for ms in numeric), [ms.name for ms in numeric if not ms.fmt]


def test_relationships_are_single_direction_and_unambiguous() -> None:
    rels = MODEL_JSON["model"]["relationships"]
    assert all("crossFilteringBehavior" not in r for r in rels), "no bidirectional filters"
    assert not any({r["fromTable"], r["toTable"]} == {"Product", "Seller"} for r in rels)
    active = [(r["fromTable"], r["toTable"]) for r in rels if r.get("isActive", True)]
    assert len(active) == len(set(active))


def test_reconciliation_covers_every_approved_kpi() -> None:
    catalog = yaml.safe_load(
        (PROJECT_ROOT / "config" / "kpi_definitions.yaml").read_text(encoding="utf-8")
    )
    kpis = {k["id"] for k in catalog["kpis"]}
    expr = next(ms.expression for ms in MODEL.measures if ms.name == "Power BI Value")
    covered = set(re.findall(r'"([a-z0-9_]+)",\s*(?:\[|CALCULATE)', expr))
    assert covered == kpis
    assert len(kpis) == 17


def test_no_dual_axis_charts_and_pages_fit_the_canvas() -> None:
    for p in rs.pages():
        for v in p.visuals:
            assert "Combo" not in v.vtype, f"{p.name}/{v.name}: dual-axis chart"
            assert v.x + v.w <= rs.W and v.y + v.h <= rs.H


def test_every_page_shows_the_synthetic_disclaimer() -> None:
    for p in rs.pages():
        texts = json.dumps([v.objects.get("_text") for v in p.visuals])
        assert "SYNTHETIC" in texts, p.name


def test_committed_project_matches_the_generator() -> None:
    on_disk = json.loads(
        (PROJECT_ROOT / "powerbi" / "MGIP.SemanticModel" / "model.bim").read_text(encoding="utf-8")
    )
    assert on_disk == json.loads(json.dumps(MODEL_JSON)), "run python powerbi/build/build_pbip.py"
    for path, obj in b.build_report().items():
        assert json.loads(path.read_text(encoding="utf-8")) == obj, path


# ---------------------------------------------------------------- timestamp conversions (fix 2026-11-23)
def _m_queries() -> dict[str, str]:
    return {
        t["name"]: "\n".join(t["partitions"][0]["source"]["expression"])
        for t in MODEL_JSON["model"]["tables"]
        if t["partitions"][0]["source"]["type"] == "m"
    }


def test_no_power_query_timestamp_conversions() -> None:
    """PostgreSQL TIMESTAMPTZ reaches Power Query as a zone-less datetime: never convert it in M."""
    for name, m in _m_queries().items():
        assert not re.search(r"DateTimeZone\.|DateTime\.|Date\.From\(", m), name


def test_customer_profile_imports_sql_computed_utc_dates() -> None:
    m = _m_queries()["CustomerProfile"]
    assert 'Item = "bi_customer_profile"' in m
    assert "Table.AddColumn" not in m
    assert '{"first_purchase_date", type date}' in m and '{"last_purchase_date", type date}' in m
    assert "first_occasion_ts" not in m and "last_occasion_ts" not in m


def test_generated_semantic_model_on_disk_contains_the_fix() -> None:
    on_disk = (PROJECT_ROOT / "powerbi" / "MGIP.SemanticModel" / "model.bim").read_text(
        encoding="utf-8"
    )
    assert "DateTimeZone" not in on_disk and "RemoveZone" not in on_disk
    assert "bi_customer_profile" in on_disk
