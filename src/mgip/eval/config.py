"""``eval/config.yaml``: dataset, pinned model, prices, budget and stage definitions (Phase 7H)."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field

from mgip.config.settings import PROJECT_ROOT
from mgip.eval.cost import Budget, Estimation, Pricing

DEFAULT_CONFIG = PROJECT_ROOT / "eval" / "config.yaml"


class Stage(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    cases: Literal["all"] | list[str]
    repeats: int = Field(ge=1)
    intent_only: bool


class EvalConfig(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    version: int
    dataset: Path
    ground_truth: Path
    results_dir: Path
    ledger: Path
    provider: Literal["anthropic", "gemini"]  # must match LLM_PROVIDER for a live stage
    model: str
    prompt_version: str
    approved_stages: list[str] = Field(default_factory=list)
    pricing: dict[str, Pricing]
    budget: Budget
    estimation: Estimation
    stages: dict[str, Stage]

    def path(self, p: Path) -> Path:
        return p if p.is_absolute() else PROJECT_ROOT / p

    @property
    def model_pricing(self) -> Pricing:
        if self.model not in self.pricing:
            raise ValueError(f"no pricing configured for the pinned model {self.model!r}")
        return self.pricing[self.model]

    def stages_dict(self) -> dict[str, Any]:
        return {k: v.model_dump() for k, v in self.stages.items()}


def load_config(path: Path = DEFAULT_CONFIG) -> EvalConfig:
    cfg = EvalConfig.model_validate(yaml.safe_load(path.read_text(encoding="utf-8")))
    if set(cfg.stages) != set(cfg.budget.stages):
        raise ValueError("every stage needs a budget entry and vice versa")
    from mgip.agent.llm import PROVIDERS  # noqa: PLC0415 (no SDK import)

    prefix = PROVIDERS[cfg.provider].model_prefix
    if not cfg.model.startswith(prefix):
        raise ValueError(f"pinned model {cfg.model!r} is not a {cfg.provider} model ({prefix}...)")
    return cfg
