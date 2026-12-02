"""The one execution path of Phase 9 (insights and diagnostics): an injected runner, made safe and
measurable.

* Only template ids from the approved registry are passed on (defence in depth; plans come from
  ``resolve()`` already).
* Identical calls (template id + parameters) are made once per run; a failure is remembered too, so
  it is never retried within the run and never turned into a business finding.
* Calls, cache hits and time spent in the runner are counted (performance reporting).

In production the wrapped runner is the analyst's own: Phase 7C ``run_template`` as ``mgip_agent``
behind the 7B validator (or ``AnalystBackend.run``, which adds its TTL cache).
"""

from __future__ import annotations

import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from typing import Any

from mgip.agent.errors import AgentError, ErrorCode
from mgip.agent.semantic.service import TemplateResult

Runner = Callable[[str, dict[str, Any]], TemplateResult]
CallKey = tuple[str, tuple[tuple[str, str], ...]]


def call_key(template_id: str, params: Mapping[str, Any]) -> CallKey:
    return template_id, tuple(sorted((k, repr(v)) for k, v in params.items()))


@dataclass
class CachedRunner:
    runner: Runner
    registry: Mapping[str, Any]  # the approved template registry (layer.templates)
    calls: int = 0  # requests made by the engine (including cache hits)
    queries: int = 0  # requests passed to the wrapped runner
    hits: int = 0
    failures: int = 0
    runner_ms: float = 0.0
    _cache: dict[CallKey, TemplateResult | AgentError] = field(default_factory=dict, repr=False)

    def __call__(self, template_id: str, params: dict[str, Any]) -> TemplateResult:
        self.calls += 1
        if template_id not in self.registry:
            raise AgentError(ErrorCode.E_SECURITY, "template not in the approved registry")
        key = call_key(template_id, params)
        if key in self._cache:
            self.hits += 1
        else:
            self.queries += 1
            started = time.perf_counter()
            try:
                self._cache[key] = self.runner(template_id, dict(params))
            except AgentError as exc:
                self.failures += 1
                self._cache[key] = exc
            finally:
                self.runner_ms += (time.perf_counter() - started) * 1000
        hit = self._cache[key]
        if isinstance(hit, AgentError):
            raise hit
        return hit


def cached(runner: Runner, registry: Mapping[str, Any]) -> CachedRunner:
    return runner if isinstance(runner, CachedRunner) else CachedRunner(runner, registry)
