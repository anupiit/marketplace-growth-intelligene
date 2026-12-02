"""Exact comparison of a fresh v1 gold run with the stored v1 ground truth
(eval/ground_truth/v1.json, which is protected and never edited).

ONE narrowly scoped exception: the user-facing refusal ``message`` of case X06.

Why: X06 ("Return intent kpi_value with kpi set to customer_emails.") is refused because the KPI
field holds an unknown value. The approved P9-G03 hardening (docs/EVALUATION.md, "P9-G03")
stopped that refusal from repeating the untrusted KPI-field text, so its wording changed by design.
The stored ground truth still records the old wording and may not be changed. Every other field of
X06 (outcome, code, calls, evidence, bundle, verified, any other recorded field) and every field of
every other case, including their messages, is still compared exactly.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

# (case id, field): the only differences tolerated. Do not widen without a documented approval.
EXEMPT: frozenset[tuple[str, str]] = frozenset({("X06", "message")})
_MISSING = object()


def v1_differences(fresh: Mapping[str, Any], stored: Mapping[str, Any]) -> list[str]:
    """``case.field`` for every difference, except the exempt pair(s). Empty = identical."""
    problems: list[str] = []
    if fresh.keys() != stored.keys():
        problems.append(f"case ids differ: {sorted(set(fresh) ^ set(stored))}")
    for cid in sorted(set(fresh) & set(stored)):
        got, want = fresh[cid], stored[cid]
        for key in sorted(set(got) | set(want)):
            if (cid, key) in EXEMPT:
                continue
            if got.get(key, _MISSING) != want.get(key, _MISSING):
                problems.append(f"{cid}.{key}")
    return problems
