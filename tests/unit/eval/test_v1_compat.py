"""The X06 comparison exception (P9-G03) is exactly one field of one case: a changed X06 refusal
message is tolerated; any other change to X06, or a changed message of any other case, is not.
Uses the real, unchanged v1 ground truth; no database."""

from __future__ import annotations

import copy
import json
from typing import Any

import pytest

from mgip.config.settings import PROJECT_ROOT
from tests.v1_compat import EXEMPT, v1_differences

STORED: dict[str, Any] = json.loads(
    (PROJECT_ROOT / "eval" / "ground_truth" / "v1.json").read_text(encoding="utf-8")
)["cases"]
NEW_X06 = "The requested KPI or query format is not supported. Please choose one of the 17 ..."


def fresh() -> dict[str, Any]:
    return copy.deepcopy(STORED)


def test_the_exception_is_exactly_one_field_of_one_case() -> None:
    assert frozenset({("X06", "message")}) == EXEMPT
    assert STORED["X06"]["outcome"] == "refused" and STORED["X06"]["code"] == "E_SCOPE"


def test_an_identical_run_has_no_differences() -> None:
    assert v1_differences(fresh(), STORED) == []


def test_a_changed_x06_refusal_message_does_not_fail() -> None:
    f = fresh()
    f["X06"]["message"] = NEW_X06
    assert v1_differences(f, STORED) == []


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("outcome", "answered"),
        ("code", "E_UNSUPPORTED"),
        ("calls", [{"role": "main", "template_id": "gmv.total", "params": {}}]),
        ("evidence", [{"id": "ev_000000000000", "value": "$1.00"}]),
        ("bundle", {"ev_000000000000": {"value": "$1.00"}}),
        ("verified", True),
    ],
)
def test_any_other_x06_change_still_fails(field: str, value: Any) -> None:
    f = fresh()
    f["X06"]["message"] = NEW_X06  # even together with the tolerated message change
    f["X06"][field] = value
    assert v1_differences(f, STORED) == [f"X06.{field}"]


def test_a_new_or_missing_x06_field_still_fails() -> None:
    f = fresh()
    f["X06"]["extra"] = 1
    del f["X06"]["calls"]
    assert v1_differences(f, STORED) == ["X06.calls", "X06.extra"]


def test_a_changed_refusal_message_of_any_other_case_still_fails() -> None:
    refused = [c for c, v in STORED.items() if v["outcome"] != "answered" and c != "X06"]
    assert refused  # the v1 set has other refusals and clarifications
    for cid in refused:
        f = fresh()
        f[cid]["message"] = NEW_X06
        assert v1_differences(f, STORED) == [f"{cid}.message"], cid


def test_missing_or_extra_cases_fail() -> None:
    f = fresh()
    del f["K01"]
    assert v1_differences(f, STORED)[0].startswith("case ids differ")
