"""Token and cost accounting with hard limits (Phase 7H).

* Prices, the exchange rate and the GST budgeting buffer come from ``eval/config.yaml``; none is
  hard-coded. The 18% GST is a **budgeting assumption**, not a confirmed billing charge.
* **Reserve, then settle.** Before every provider attempt, :meth:`CostLedger.reserve` checks the
  attempt's *worst case* against every limit and records it as spent. The worst case is every
  estimated input token at the dearest input rate (a cache write costs more than plain input), plus
  the full output limit (thinking included). If any limit would be crossed, :class:`BudgetExceeded`
  is raised and nothing is sent. After the attempt, :meth:`CostLedger.settle` replaces the
  reservation with the provider's reported usage. A failed attempt reports no usage and keeps its
  worst case (the provider may have billed it). A crash between the two leaves the reservation
  counted, so a resumed run can never hide spend or reset a limit.
* **Usage semantics** (Anthropic API): ``output_tokens`` includes thinking tokens; ``input_tokens``
  is the uncached remainder, with cache writes and cache reads reported separately. Each is priced
  at its own rate, and all three count toward the input-token limits.
* The ledger is a JSON file that accumulates across stages, so stage limits and the overall cap hold
  across separate runs. A live run holds a lock file, so two runs cannot share the budget unseen.
"""

from __future__ import annotations

import json
import math
import os
import time
from dataclasses import asdict, dataclass, field
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from mgip.agent.llm.base import TokenUsage

MTOK = Decimal(1_000_000)
CHARS_PER_TOKEN = 3  # conservative (English prose is nearer 4); overstates input tokens


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class Pricing(_Strict):
    """USD per million tokens (list price)."""

    input: Decimal
    output: Decimal
    cache_write_5m: Decimal
    cache_read: Decimal


class Limits(_Strict):
    max_attempts: int = Field(gt=0)
    max_input_tokens: int = Field(gt=0)
    max_output_tokens: int = Field(gt=0)
    stop_at_inr: Decimal = Field(gt=0)


class Budget(_Strict):
    hard_cap_inr: Decimal = Field(gt=0)
    inr_per_usd: Decimal = Field(gt=0)
    gst_buffer: Decimal = Field(ge=0)  # budgeting assumption, not a confirmed charge
    overall: Limits
    stages: dict[str, Limits]

    def to_inr(self, usd: Decimal) -> Decimal:
        return usd * self.inr_per_usd * (1 + self.gst_buffer)


class Estimation(_Strict):
    request_overhead_tokens: int = Field(ge=0)
    max_output_tokens_per_request: int = Field(gt=0)
    context_window_tokens: int = Field(gt=0)  # of the pinned model (input + output)
    assumed_output_tokens: dict[str, int]  # purpose -> tokens, incl. thinking (conservative)
    retry_margin: Decimal = Field(ge=0)
    redraft_rate: Decimal = Field(ge=0, le=1)


def estimate_input_tokens(chars: int, overhead: int) -> int:
    return math.ceil(chars / CHARS_PER_TOKEN) + overhead


def usd(usage: TokenUsage, p: Pricing) -> Decimal:
    """Cost of one reported usage at list price (cache writes at the 5-minute rate)."""
    return (
        Decimal(usage.input_tokens) * p.input
        + Decimal(usage.output_tokens) * p.output
        + Decimal(usage.cache_creation_input_tokens) * p.cache_write_5m
        + Decimal(usage.cache_read_input_tokens) * p.cache_read
    ) / MTOK


def money(x: Decimal, places: str = "0.0001") -> str:
    return str(x.quantize(Decimal(places), rounding=ROUND_HALF_UP))


class BudgetExceeded(RuntimeError):  # noqa: N818 (domain name; not an LlmError, so never retried)
    """A limit would be crossed by the next attempt. The run must stop."""


class LedgerLocked(RuntimeError):  # noqa: N818 (domain name)
    """Another live run holds the ledger, or a crashed run left its lock (remove it by hand)."""


class LedgerWriteFailed(BudgetExceeded):
    """The ledger could not be persisted. A BudgetExceeded, so the run STOPS: it never continues
    with spend that is only in memory."""


SAVE_ATTEMPTS = 25  # Windows: another process (antivirus, indexer) can briefly lock the file
SAVE_BACKOFF_S = 0.02


@dataclass
class Totals:
    attempts: int = 0
    failed_attempts: int = 0
    input_tokens: int = 0  # uncached input only, as the API reports it
    output_tokens: int = 0  # includes thinking tokens (billed as output)
    cache_read_input_tokens: int = 0
    cache_creation_input_tokens: int = 0
    usd: str = "0"

    @property
    def prompt_tokens(self) -> int:
        """Every input token, cached or not: what the input-token limits count."""
        return self.input_tokens + self.cache_read_input_tokens + self.cache_creation_input_tokens

    def add(self, u: TokenUsage, cost: Decimal, *, attempts: int = 0, failed: int = 0) -> None:
        self.attempts += attempts
        self.failed_attempts += failed
        self.input_tokens += u.input_tokens
        self.output_tokens += u.output_tokens
        self.cache_read_input_tokens += u.cache_read_input_tokens
        self.cache_creation_input_tokens += u.cache_creation_input_tokens
        self.usd = str(Decimal(self.usd) + cost)


def _neg(u: TokenUsage) -> TokenUsage:
    return TokenUsage(
        -u.input_tokens,
        -u.output_tokens,
        -u.cache_read_input_tokens,
        -u.cache_creation_input_tokens,
    )


@dataclass(frozen=True)
class Reservation:
    """The worst case of one attempt, already counted as spent until it is settled."""

    id: int
    usage: TokenUsage
    usd: Decimal


@dataclass
class CostLedger:
    """Cumulative spend across stages, persisted to ``path`` after every change."""

    path: Path | None
    budget: Budget
    pricing: Pricing
    stage: str
    overall: Totals = field(default_factory=Totals)
    by_stage: dict[str, Totals] = field(default_factory=dict)
    pending: dict[int, dict[str, Any]] = field(default_factory=dict)
    unsettled_from_previous_runs: int = 0
    _next_id: int = 1
    _lock: Path | None = None

    @classmethod
    def open(
        cls,
        path: Path | None,
        budget: Budget,
        pricing: Pricing,
        stage: str,
        *,
        lock: bool = False,
    ) -> CostLedger:
        if stage not in budget.stages:
            raise ValueError(f"unknown stage {stage!r}; configured: {sorted(budget.stages)}")
        led = cls(path, budget, pricing, stage)
        if path is not None and lock:
            led._acquire(path.with_name(path.name + ".lock"))
        if path is not None and path.exists():
            data = json.loads(path.read_text(encoding="utf-8"))
            led.overall = Totals(**data["overall"])
            led.by_stage = {k: Totals(**v) for k, v in data["by_stage"].items()}
            # reservations a crashed run never settled are already in the totals at worst case
            led.unsettled_from_previous_runs = int(data.get("unsettled_reservations", 0)) + len(
                data.get("pending", {})
            )
        led.by_stage.setdefault(stage, Totals())
        led._save()
        return led

    def _acquire(self, lock: Path) -> None:
        lock.parent.mkdir(parents=True, exist_ok=True)
        try:
            fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        except FileExistsError:
            raise LedgerLocked(f"{lock} exists: another live run is active or crashed") from None
        os.write(fd, str(os.getpid()).encode())
        os.close(fd)
        self._lock = lock

    def close(self) -> None:
        if self._lock is not None:
            self._lock.unlink(missing_ok=True)
            self._lock = None

    # ------------------------------------------------------------------ worst case
    def worst_case(self, input_tokens: int, max_output: int) -> tuple[TokenUsage, Decimal]:
        u = TokenUsage(input_tokens=input_tokens, output_tokens=max_output)
        dearest_input = max(self.pricing.input, self.pricing.cache_write_5m)
        cost = (
            Decimal(input_tokens) * dearest_input + Decimal(max_output) * self.pricing.output
        ) / MTOK
        return u, cost

    def check(self, input_tokens: int, max_output: int) -> None:
        """Raise BudgetExceeded if the next attempt's worst case could cross any limit."""
        worst, add_usd = self.worst_case(input_tokens, max_output)
        for name, totals, limits in (
            ("overall", self.overall, self.budget.overall),
            (f"stage {self.stage}", self.by_stage[self.stage], self.budget.stages[self.stage]),
        ):
            spent_inr = self.budget.to_inr(Decimal(totals.usd) + add_usd)
            problems = []
            if totals.attempts + 1 > limits.max_attempts:
                problems.append(f"attempts {totals.attempts + 1} > {limits.max_attempts}")
            if totals.prompt_tokens + worst.input_tokens > limits.max_input_tokens:
                problems.append("input-token limit")
            if totals.output_tokens + worst.output_tokens > limits.max_output_tokens:
                problems.append("output-token limit")
            if spent_inr > limits.stop_at_inr:
                problems.append(f"INR {money(spent_inr, '0.01')} > stop {limits.stop_at_inr}")
            if spent_inr > self.budget.hard_cap_inr:
                problems.append("hard cap")
            if problems:
                raise BudgetExceeded(f"{name}: " + "; ".join(problems))

    # ------------------------------------------------------------------ reserve / settle
    def reserve(self, input_tokens: int, max_output: int) -> Reservation:
        self.check(input_tokens, max_output)
        worst, cost = self.worst_case(input_tokens, max_output)
        r = Reservation(self._next_id, worst, cost)
        self._next_id += 1
        for t in (self.overall, self.by_stage[self.stage]):
            t.add(worst, cost, attempts=1)
        self.pending[r.id] = {"input": input_tokens, "output": max_output, "usd": str(cost)}
        self._save()  # persisted BEFORE the attempt is sent
        return r

    def settle(self, r: Reservation, usage: TokenUsage | None) -> Decimal:
        """Replace a reservation with the reported usage. ``None`` means the attempt failed and
        reported nothing: it stays charged at its worst case. Returns the amount charged."""
        if r.id not in self.pending:
            raise ValueError(f"reservation {r.id} is not pending")
        del self.pending[r.id]
        if usage is None:
            for t in (self.overall, self.by_stage[self.stage]):
                t.failed_attempts += 1
            self._save()
            return r.usd
        cost = usd(usage, self.pricing)
        for t in (self.overall, self.by_stage[self.stage]):
            t.add(_neg(r.usage), -r.usd)
            t.add(usage, cost)
        self._save()
        return cost

    def charge(self, usage: TokenUsage, *, failed: bool = False) -> Decimal:
        """Record an attempt without a reservation (tests and tooling only; live uses reserve)."""
        cost = usd(usage, self.pricing)
        for t in (self.overall, self.by_stage[self.stage]):
            t.add(usage, cost, attempts=1, failed=int(failed))
        self._save()
        return cost

    def summary(self) -> dict[str, Any]:
        def view(t: Totals) -> dict[str, Any]:
            d = asdict(t)
            d["prompt_tokens"] = t.prompt_tokens
            d["usd"] = money(Decimal(t.usd))
            d["inr_budgeted"] = money(self.budget.to_inr(Decimal(t.usd)), "0.01")
            return d

        return {
            "overall": view(self.overall),
            "by_stage": {k: view(v) for k, v in sorted(self.by_stage.items())},
            "unsettled_reservations": self.unsettled_from_previous_runs + len(self.pending),
            "inr_per_usd": str(self.budget.inr_per_usd),
            "gst_buffer_assumed": str(self.budget.gst_buffer),
        }

    def _save(self) -> None:
        if self.path is None:
            return
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".tmp")
        payload = {
            "overall": asdict(self.overall),
            "by_stage": {k: asdict(v) for k, v in self.by_stage.items()},
            "pending": {str(k): v for k, v in self.pending.items()},
            "unsettled_reservations": self.unsettled_from_previous_runs,
        }
        text = json.dumps(payload, indent=2)
        last: OSError | None = None
        for attempt in range(SAVE_ATTEMPTS):
            try:
                tmp.write_text(text, encoding="utf-8")
                tmp.replace(self.path)  # atomic; on Windows it can be refused transiently
                return
            except PermissionError as exc:  # measured: about 6 in 10,000 replaces (Phase 7H)
                last = exc
                time.sleep(SAVE_BACKOFF_S * (attempt + 1))
        raise LedgerWriteFailed(
            f"ledger {self.path} could not be written after {SAVE_ATTEMPTS} attempts "
            f"({type(last).__name__}); the run stops"
        )
