"""Live-readiness checklist (Phase 7H): everything a live stage needs, checked WITHOUT a request.

No SDK client is built, no network call is made and no secret is read beyond "is it set". The
result says exactly what is still missing (typically: the API key and the stage approval), for
either provider.
"""

from __future__ import annotations

import importlib.util
import json
from dataclasses import dataclass
from typing import Any

from mgip.agent.graph import prompts
from mgip.agent.llm import PROVIDERS
from mgip.config.settings import Settings
from mgip.eval.config import EvalConfig

# items that only the owner can provide; everything else must already be in order
OWNER_ITEMS = frozenset({"api_key", "stage_approved", "pricing"})


@dataclass(frozen=True)
class Check:
    item: str
    ok: bool
    detail: str


def preflight(cfg: EvalConfig, settings: Settings, ds_sha: str, stage: str) -> list[Check]:
    spec = PROVIDERS[cfg.provider]
    checks: list[Check] = []

    def add(item: str, ok: bool, detail: str) -> None:
        checks.append(Check(item, ok, detail))

    add("stage_defined", stage in cfg.stages, f"stage {stage} in eval/config.yaml")
    add(
        "stage_approved",
        stage in cfg.approved_stages,
        f"approved_stages={cfg.approved_stages} (the owner adds {stage} after written approval)",
    )
    add(
        "prompt_version",
        cfg.prompt_version == prompts.PROMPT_VERSION,
        f"config {cfg.prompt_version}, code {prompts.PROMPT_VERSION}",
    )
    gt_path = cfg.path(cfg.ground_truth)
    gt_ok, gt_detail = False, f"missing: {gt_path}"
    if gt_path.exists():
        gt = json.loads(gt_path.read_text(encoding="utf-8"))
        gt_ok = gt.get("dataset_sha256") == ds_sha
        gt_detail = "matches the dataset" if gt_ok else "built from another dataset version"
    add("ground_truth", gt_ok, gt_detail)
    add(
        "provider_matches",
        settings.llm_provider == cfg.provider,
        f"LLM_PROVIDER={settings.llm_provider}, eval pins {cfg.provider}",
    )
    add(
        "model_matches",
        settings.llm_model == cfg.model,
        f"LLM_MODEL={settings.llm_model}, eval pins {cfg.model}",
    )
    add(
        "model_family",
        cfg.model.startswith(spec.model_prefix),
        f"{cfg.model} vs {spec.model_prefix}...",
    )
    has_price = cfg.model in cfg.pricing
    add(
        "pricing",
        has_price,
        "list prices configured" if has_price else f"add official list prices for {cfg.model}",
    )
    window = cfg.estimation.context_window_tokens
    add("context_window", window > 0, f"{window} tokens configured for the pinned model")
    key: Any = {"anthropic": settings.anthropic_api_key, "gemini": settings.gemini_api_key}[
        cfg.provider
    ]
    add("api_key", key is not None, f"{spec.key_env} is {'set' if key is not None else 'empty'}")
    sdk = importlib.util.find_spec(spec.sdk_module.split(".")[0]) is not None
    add("sdk_installed", sdk, spec.sdk_module if sdk else spec.install_hint)
    ledger = cfg.path(cfg.ledger)
    lock = ledger.with_name(ledger.name + ".lock")
    add(
        "ledger_unlocked",
        not lock.exists(),
        "no other live run" if not lock.exists() else str(lock),
    )
    live_runs = (
        sorted(cfg.path(cfg.results_dir).glob("live-*"))
        if cfg.path(cfg.results_dir).exists()
        else []
    )
    add(
        "ledger_consistent",
        not live_runs or ledger.exists(),
        f"{len(live_runs)} live run(s); ledger {'present' if ledger.exists() else 'absent'}",
    )
    return checks


def summary(checks: list[Check]) -> tuple[bool, list[str], list[str]]:
    """(ready, owner items missing, other problems)."""
    owner = [c.item for c in checks if not c.ok and c.item in OWNER_ITEMS]
    other = [c.item for c in checks if not c.ok and c.item not in OWNER_ITEMS]
    return not owner and not other, owner, other
