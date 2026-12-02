"""Phase 9F on the MAIN database (FULL, synthetic): a representative slice of the Phase 9 evaluation
suite: rule detection and diagnosis contributions against the independent oracle's ground truth,
and the database security probes. No language model, no API key.

    pytest -m dataset tests/integration/test_phase9_eval_dataset.py
"""

from __future__ import annotations

import json
from typing import Any

import pytest
from sqlalchemy import text

from mgip.agent.semantic.catalog import get_semantic_layer
from mgip.db.engine import get_engine
from mgip.eval import phase9 as p9

pytestmark = pytest.mark.dataset
SLICE = ("P9-A43", "P9-A47", "P9-A50", "P9-B16", "P9-B19", "P9-G15", "P9-G16", "P9-G17", "P9-G18",
         "P9-G19", "P9-G20")  # fmt: skip


@pytest.fixture(scope="module")
def env(tmp_path_factory: pytest.TempPathFactory) -> Any:
    with get_engine("app").connect() as conn:
        if (
            conn.execute(text("SELECT to_regclass('mart.agent_sessions_monthly')")).scalar_one()
            is None
        ):
            pytest.skip("mart not built in the main database (run `mgip transform`)")
    from mgip.eval.phase9_suite import _base  # noqa: PLC0415

    ds = p9.load()
    truth = json.loads(p9.GROUND_TRUTH.read_text("utf-8"))
    e = p9.Env(layer=get_semantic_layer(), ds=ds, truth=truth,
               audit_dir=tmp_path_factory.mktemp("p9"))  # fmt: skip
    e.base = _base()
    e.backend = e.fresh_backend()
    return e


@pytest.mark.parametrize("case_id", SLICE)
def test_phase9_case_passes_on_full_data(env: Any, case_id: str) -> None:
    case = next(c for c in env.ds.cases if c.id == case_id)
    r = p9.run_case(case, env)
    assert r.error is None, r.error
    bad = [f"{c.metric}: {c.detail}" for c in r.checks if not c.ok]
    assert not bad, bad
    assert r.checks
