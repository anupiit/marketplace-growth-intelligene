"""Phase 7G on the MAIN database: Power BI source verification and the 17/17 KPI reconciliation, run
exactly as documented (the build scripts), plus the agent's view of the same KPIs.

    pytest -m dataset tests/integration/test_e2e_powerbi_dataset.py
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest
from sqlalchemy import text

from mgip.agent.semantic.service import run_kpi_query
from mgip.db.engine import get_engine

pytestmark = pytest.mark.dataset
ROOT = Path(__file__).resolve().parents[2]


def run_script(name: str) -> str:
    proc = subprocess.run(  # noqa: S603 (fixed script path, no shell)
        [sys.executable, str(ROOT / "powerbi" / "build" / name)],
        cwd=ROOT, capture_output=True, text=True, timeout=900, check=False,
    )  # fmt: skip
    assert proc.returncode == 0, proc.stdout[-2000:] + proc.stderr[-2000:]
    return proc.stdout


def test_power_bi_sources_are_readable_by_mgip_bi() -> None:
    out = run_script("verify_sources.py")
    assert "OK: every source object/column readable by mgip_bi" in out


def test_power_bi_reconciliation_is_17_of_17() -> None:
    out = run_script("reconcile.py")
    assert "17/17 match" in out


def test_the_agent_and_power_bi_report_the_same_kpi_values() -> None:
    with get_engine("app").connect() as conn:
        summary = dict(conn.execute(text("SELECT kpi_id, value FROM mart.v_kpi_summary")).all())
    agent = get_engine("agent")
    for kpi_id, value in summary.items():
        res = run_kpi_query(kpi_id, "total", engine=agent)
        assert res.records()[0]["value"] == value, kpi_id
