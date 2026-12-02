"""Phase 7H cost controls: pricing, usage semantics, reserve/settle, crash and resume safety."""

from __future__ import annotations

import itertools
import json
from decimal import Decimal
from pathlib import Path
from typing import Any

import pytest

from mgip.agent.llm.base import TokenUsage
from mgip.eval.config import load_config
from mgip.eval.cost import (
    Budget,
    BudgetExceeded,
    CostLedger,
    LedgerLocked,
    LedgerWriteFailed,
    Limits,
    Pricing,
    usd,
)

PRICE = Pricing(
    input=Decimal("2.00"),
    output=Decimal("10.00"),
    cache_write_5m=Decimal("2.50"),
    cache_read=Decimal("0.10"),
)
M = Decimal(10**6)


def budget(
    stop: str = "850",
    attempts: int = 400,
    stage_stop: str = "40",
    max_in: int = 10**7,
    max_out: int = 10**7,
) -> Budget:
    lim = Limits(
        max_attempts=attempts,
        max_input_tokens=max_in,
        max_output_tokens=max_out,
        stop_at_inr=Decimal(stop),
    )
    stage = Limits(
        max_attempts=attempts,
        max_input_tokens=max_in,
        max_output_tokens=max_out,
        stop_at_inr=Decimal(stage_stop),
    )
    return Budget(
        hard_cap_inr=Decimal(1000),
        inr_per_usd=Decimal(95),
        gst_buffer=Decimal("0.18"),
        overall=lim,
        stages={"B": stage, "C": stage},
    )


# ---------------------------------------------------------------------------- usage semantics
def test_each_usage_field_is_priced_at_its_own_rate() -> None:
    # input_tokens is the UNCACHED remainder; cache writes and reads are separate fields
    u = TokenUsage(
        input_tokens=1_000_000,
        output_tokens=100_000,
        cache_read_input_tokens=1_000_000,
        cache_creation_input_tokens=1_000_000,
    )
    assert usd(u, PRICE) == Decimal("2.00") + Decimal("1.00") + Decimal("0.10") + Decimal("2.50")


def test_thinking_tokens_are_output_tokens_and_count_against_the_output_limit() -> None:
    # the API reports thinking inside output_tokens; 3,900 of the 4,000 here are thinking
    led = CostLedger.open(None, budget(max_out=5000), PRICE, "B")
    r = led.reserve(1000, 4096)
    led.settle(r, TokenUsage(input_tokens=1000, output_tokens=4000))
    assert led.overall.output_tokens == 4000
    assert Decimal(led.overall.usd) == (1000 * PRICE.input + 4000 * PRICE.output) / M
    with pytest.raises(BudgetExceeded, match="output-token limit"):
        led.check(10, 4096)  # 4,000 + 4,096 > 5,000


def test_cached_tokens_count_toward_the_input_limit() -> None:
    led = CostLedger.open(None, budget(max_in=10_000), PRICE, "B")
    r = led.reserve(3000, 100)
    # only 100 uncached; 2,900 came from / went to the cache - they still count
    led.settle(
        r, TokenUsage(100, 50, cache_read_input_tokens=2000, cache_creation_input_tokens=900)
    )
    assert led.overall.prompt_tokens == 3000
    led.reserve(6000, 100)  # 3,000 + 6,000 <= 10,000
    with pytest.raises(BudgetExceeded, match="input-token limit"):
        led.check(1001, 100)  # 9,000 + 1,001 > 10,000


def test_the_reserved_worst_case_bounds_every_possible_settled_cost() -> None:
    """Any split of the estimated input across uncached / cache write / cache read, with any
    output up to the limit, costs no more than the reservation."""
    led = CostLedger.open(None, budget(), PRICE, "B")
    est, cap = 3000, 4096
    _, worst = led.worst_case(est, cap)
    assert worst == (est * PRICE.cache_write_5m + cap * PRICE.output) / M
    steps = range(0, est + 1, 500)
    for i, w in itertools.product(steps, steps):
        if i + w > est:
            continue
        for out in (0, 1, cap // 2, cap):
            u = TokenUsage(
                i, out, cache_read_input_tokens=est - i - w, cache_creation_input_tokens=w
            )
            assert usd(u, PRICE) <= worst


def test_inr_includes_the_exchange_rate_and_the_gst_budgeting_buffer() -> None:
    assert budget().to_inr(Decimal(1)) == Decimal("112.10")  # 95 x 1.18


# ---------------------------------------------------------------------------- reserve / settle
def test_check_stops_before_an_attempt_whose_worst_case_crosses_the_stage_stop() -> None:
    # worst case: 3,000 in at 2.50 + 4,096 out at 10.00 = 0.04846 USD = 5.43 INR
    with pytest.raises(BudgetExceeded, match="stage B"):
        CostLedger.open(None, budget(stage_stop="5.40"), PRICE, "B").check(3000, 4096)
    CostLedger.open(None, budget(stage_stop="5.45"), PRICE, "B").check(3000, 4096)


def test_successful_attempt_is_settled_at_reported_usage() -> None:
    led = CostLedger.open(None, budget(), PRICE, "B")
    r = led.reserve(3000, 4096)
    assert Decimal(led.overall.usd) == r.usd  # counted as spent before anything is sent
    cost = led.settle(r, TokenUsage(2500, 300))
    assert cost == (2500 * PRICE.input + 300 * PRICE.output) / M
    assert Decimal(led.overall.usd) == cost
    assert led.overall.attempts == 1 and led.overall.failed_attempts == 0
    assert led.overall.input_tokens == 2500 and led.overall.output_tokens == 300
    with pytest.raises(ValueError, match="not pending"):
        led.settle(r, TokenUsage(1, 1))  # a reservation cannot be settled twice


def test_failed_attempt_stays_charged_at_its_worst_case() -> None:
    led = CostLedger.open(None, budget(), PRICE, "B")
    r = led.reserve(3000, 4096)
    assert led.settle(r, None) == r.usd
    assert Decimal(led.overall.usd) == r.usd
    assert led.overall.failed_attempts == 1
    assert led.overall.output_tokens == 4096


def test_attempt_limit_counts_every_attempt() -> None:
    led = CostLedger.open(None, budget(attempts=2), PRICE, "B")
    for _ in range(2):
        led.settle(led.reserve(100, 100), TokenUsage(100, 100))
    with pytest.raises(BudgetExceeded, match="attempts 3 > 2"):
        led.reserve(100, 100)


# ---------------------------------------------------------------------------- crash and resume
def test_a_crash_between_send_and_settle_leaves_the_worst_case_counted(tmp_path: Path) -> None:
    p = tmp_path / "ledger.json"
    led = CostLedger.open(p, budget(), PRICE, "B")
    r = led.reserve(3000, 4096)  # ... the process dies here, before settle
    on_disk = json.loads(p.read_text(encoding="utf-8"))
    assert on_disk["pending"] and Decimal(on_disk["overall"]["usd"]) == r.usd
    again = CostLedger.open(p, budget(), PRICE, "B")  # the resumed run
    assert Decimal(again.overall.usd) == r.usd and again.overall.attempts == 1
    assert again.summary()["unsettled_reservations"] == 1
    third = CostLedger.open(p, budget(), PRICE, "C")  # still remembered on later opens
    assert third.summary()["unsettled_reservations"] == 1


def test_resuming_never_resets_stage_or_overall_limits(tmp_path: Path) -> None:
    p = tmp_path / "ledger.json"
    b = budget(attempts=3)
    led = CostLedger.open(p, b, PRICE, "B")
    for _ in range(3):
        led.settle(led.reserve(100, 100), TokenUsage(100, 100))
    resumed = CostLedger.open(p, b, PRICE, "B")
    with pytest.raises(BudgetExceeded, match="attempts 4 > 3"):
        resumed.reserve(100, 100)
    other_stage = CostLedger.open(p, b, PRICE, "C")  # the overall limit spans stages
    with pytest.raises(BudgetExceeded, match="overall"):
        other_stage.reserve(100, 100)


def test_spend_carries_across_stages_into_the_overall_stop(tmp_path: Path) -> None:
    p = tmp_path / "ledger.json"
    b = budget(stop="10", stage_stop="8")
    b_led = CostLedger.open(p, b, PRICE, "B")
    b_led.settle(b_led.reserve(3000, 4096), None)  # 5.43 INR, failed: kept at worst case
    c_led = CostLedger.open(p, b, PRICE, "C")
    assert c_led.by_stage["C"].attempts == 0  # stage C itself is fresh...
    with pytest.raises(BudgetExceeded, match="overall"):
        c_led.reserve(3000, 4096)  # ...but 5.43 + 5.43 > 10 overall


def test_only_one_live_run_can_hold_the_ledger(tmp_path: Path) -> None:
    p = tmp_path / "ledger.json"
    first = CostLedger.open(p, budget(), PRICE, "B", lock=True)
    with pytest.raises(LedgerLocked):
        CostLedger.open(p, budget(), PRICE, "B", lock=True)
    first.close()
    CostLedger.open(p, budget(), PRICE, "B", lock=True).close()


def test_unknown_stage_is_rejected() -> None:
    with pytest.raises(ValueError, match="unknown stage"):
        CostLedger.open(None, budget(), PRICE, "Z")


# ---------------------------------------------------------------------------- project config
def test_project_config_is_locked_and_its_limits_cannot_reach_the_cap() -> None:
    cfg = load_config()
    assert cfg.approved_stages == []  # no live stage is approved in the repository
    assert cfg.model == "claude-sonnet-5-5"
    assert cfg.budget.hard_cap_inr == Decimal(1000)
    assert cfg.budget.inr_per_usd == Decimal(95)
    assert cfg.budget.gst_buffer == Decimal("0.18")
    p = cfg.model_pricing
    o = cfg.budget.overall
    assert o.stop_at_inr < cfg.budget.hard_cap_inr
    dear = max(p.input, p.cache_write_5m)
    ceiling = (o.max_input_tokens * dear + o.max_output_tokens * p.output) / M
    assert cfg.budget.to_inr(ceiling) < o.stop_at_inr  # token limits alone cannot reach the stop
    for name, st in cfg.budget.stages.items():
        assert st.stop_at_inr <= o.stop_at_inr, name
    assert cfg.estimation.max_output_tokens_per_request == 4096  # = gateway MAX_OUTPUT_TOKENS


# ---------------------------------------------------------------------------- persistence on Windows
def _flaky_replace(monkeypatch: pytest.MonkeyPatch, failures: int) -> list[int]:
    calls = [0]
    real = Path.replace

    def replace(self: Path, target: Any) -> Any:
        calls[0] += 1
        if calls[0] <= failures:
            raise PermissionError(5, "Access is denied")
        return real(self, target)

    monkeypatch.setattr(Path, "replace", replace)
    monkeypatch.setattr("mgip.eval.cost.SAVE_BACKOFF_S", 0.0)
    return calls


def test_a_transiently_locked_ledger_file_is_retried(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Measured in 7H: about 6 in 10,000 atomic replaces are refused on Windows."""
    p = tmp_path / "ledger.json"
    led = CostLedger.open(p, budget(), PRICE, "B")
    _flaky_replace(monkeypatch, failures=3)
    r = led.reserve(3000, 4096)
    on_disk = json.loads(p.read_text(encoding="utf-8"))
    assert Decimal(on_disk["overall"]["usd"]) == r.usd  # persisted despite three refusals


def test_a_ledger_that_cannot_be_written_stops_the_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    p = tmp_path / "ledger.json"
    led = CostLedger.open(p, budget(), PRICE, "B")
    _flaky_replace(monkeypatch, failures=10**6)
    with pytest.raises(LedgerWriteFailed):
        led.reserve(3000, 4096)
    assert issubclass(LedgerWriteFailed, BudgetExceeded)  # so run_cases stops, never continues


def test_after_a_sent_request_a_failed_save_leaves_the_reserved_worst_case_on_disk(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    p = tmp_path / "ledger.json"
    led = CostLedger.open(p, budget(), PRICE, "B")
    r = led.reserve(3000, 4096)  # saved before the request is sent
    _flaky_replace(monkeypatch, failures=10**6)
    with pytest.raises(LedgerWriteFailed):
        led.settle(r, TokenUsage(100, 10))
    on_disk = json.loads(p.read_text(encoding="utf-8"))
    assert Decimal(on_disk["overall"]["usd"]) == r.usd  # the conservative worst case remains
