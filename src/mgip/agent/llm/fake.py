"""Deterministic offline gateway for tests (Phase 7E): no network, no key, no cost.

``FakeGateway`` returns scripted outputs (or raises scripted errors) per purpose, in order, and
records what it was asked so tests can assert on prompts. Outputs still go through the base
gateway's strict validation and retry policy, exactly like a real provider.
"""

from __future__ import annotations

from collections import defaultdict, deque
from collections.abc import Callable, Iterable
from dataclasses import dataclass

from mgip.agent.llm.base import LlmGateway, LlmRequest, RetryPolicy, T, TokenUsage

Scripted = object | Exception | Callable[[LlmRequest], object]


@dataclass(frozen=True)
class RecordedCall:
    purpose: str
    schema: str
    request: LlmRequest


class FakeGateway(LlmGateway):
    provider = "fake"
    model = "fake-model"

    def __init__(
        self,
        script: dict[str, Iterable[Scripted]] | None = None,
        *,
        retry: RetryPolicy | None = None,
    ) -> None:
        super().__init__(retry or RetryPolicy(max_retries=2, sleep=lambda _s: None))
        self._script: dict[str, deque[Scripted]] = defaultdict(deque)
        for purpose, items in (script or {}).items():
            self._script[purpose].extend(items)
        self.calls: list[RecordedCall] = []

    def queue(self, purpose: str, *items: Scripted) -> None:
        self._script[purpose].extend(items)

    def _call(self, request: LlmRequest, schema: type[T]) -> tuple[object, TokenUsage, str | None]:
        self.calls.append(RecordedCall(request.purpose, schema.__name__, request))
        queue = self._script[request.purpose]
        if not queue:
            raise AssertionError(f"FakeGateway: no scripted output left for '{request.purpose}'")
        item = queue.popleft()
        if isinstance(item, Exception):
            raise item
        if callable(item):
            item = item(request)
        return item, TokenUsage(input_tokens=100, output_tokens=20), f"fake-{len(self.calls)}"
