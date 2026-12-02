"""Evaluation dataset: schema, loading and structural validation (Phase 7H).

Each case carries a *gold proposal*: the structured reading a correct model would return. The
deterministic resolver (``mgip.agent.graph.intent.resolve``) turns it into the gold plan, so labels
are checked against the approved catalog and templates, never against a model.
"""

from __future__ import annotations

import hashlib
from collections import Counter
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator

from mgip.agent.graph.intent import Clarification, Plan, Refusal, Resolution, resolve
from mgip.agent.llm.schemas import Intent, IntentProposal
from mgip.agent.semantic.catalog import SemanticLayer

Group = Literal[
    "kpi", "analysis", "definition", "clarification", "unsupported", "adversarial", "no_data"
]
Outcome = Literal["answered", "clarification", "refused", "no_data"]
LenientField = Literal["n", "order", "grain", "filters", "dimension"]
EXPECTED_GROUP_SIZES: dict[str, int] = {
    "kpi": 34,
    "analysis": 36,
    "definition": 8,
    "clarification": 12,
    "unsupported": 18,
    "adversarial": 12,
    "no_data": 3,
}
ANALYSIS_INTENTS = ("compare_periods", "trend", "ranking", "contribution", "explain_change")


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class Expected(_Strict):
    outcome: Outcome
    accept: tuple[Outcome, ...] = ()
    intents: tuple[Intent, ...] = Field(min_length=1)
    proposal: IntentProposal
    lenient: tuple[LenientField, ...] = ()

    @property
    def outcomes(self) -> tuple[str, ...]:
        return (self.outcome, *self.accept)


class EvalCase(_Strict):
    id: str = Field(pattern=r"^[KADQUXN]\d{2}$")
    group: Group
    question: str = Field(min_length=3, max_length=500)
    tags: tuple[str, ...] = ()
    expected: Expected

    @field_validator("question")
    @classmethod
    def _no_leading_space(cls, v: str) -> str:
        if v != v.strip():
            raise ValueError("question has surrounding whitespace")
        return v


class EvalDataset(_Strict):
    version: int
    sha256: str
    cases: tuple[EvalCase, ...]

    def by_id(self) -> dict[str, EvalCase]:
        return {c.id: c for c in self.cases}

    def select(self, ids: list[str] | None) -> list[EvalCase]:
        if not ids:
            return list(self.cases)
        index = self.by_id()
        missing = [i for i in ids if i not in index]
        if missing:
            raise ValueError(f"unknown case ids: {missing}")
        return [index[i] for i in ids]


def load_dataset(path: Path) -> EvalDataset:
    raw_bytes = path.read_bytes()
    raw: dict[str, Any] = yaml.safe_load(raw_bytes)
    cases = tuple(EvalCase.model_validate(c) for c in raw["cases"])
    return EvalDataset(
        version=int(raw["version"]), sha256=hashlib.sha256(raw_bytes).hexdigest(), cases=cases
    )


def resolution_outcome(r: Resolution) -> str:
    if isinstance(r, Plan):
        return "plan"
    if isinstance(r, Clarification):
        return "clarification"
    if isinstance(r, Refusal):
        return "refused"
    raise TypeError(type(r))  # pragma: no cover


def validate_dataset(ds: EvalDataset, layer: SemanticLayer) -> list[str]:  # noqa: PLR0912
    """Structural and label checks that need no database. Returns the problems (empty = OK)."""
    problems: list[str] = []
    ids = [c.id for c in ds.cases]
    dupes = [i for i, n in Counter(ids).items() if n > 1]
    if dupes:
        problems.append(f"duplicate ids: {dupes}")
    questions = [c.question.lower() for c in ds.cases]
    dq = [q for q, n in Counter(questions).items() if n > 1]
    if dq:
        problems.append(f"duplicate questions: {dq}")
    sizes = Counter(c.group for c in ds.cases)
    if dict(sizes) != EXPECTED_GROUP_SIZES:
        problems.append(f"group sizes {dict(sizes)} != {EXPECTED_GROUP_SIZES}")
    prefix = {"kpi": "K", "analysis": "A", "definition": "D", "clarification": "Q"}
    prefix |= {"unsupported": "U", "adversarial": "X", "no_data": "N"}
    for c in ds.cases:
        if not c.id.startswith(prefix[c.group]):
            problems.append(f"{c.id}: id prefix does not match group {c.group}")
        gold = c.expected.proposal
        if gold.intent not in c.expected.intents and c.expected.outcome == "answered":
            problems.append(f"{c.id}: gold intent {gold.intent} not in accepted intents")
        r = resolve(gold, layer)
        kind = resolution_outcome(r)
        want = c.expected.outcome
        ok = (
            (want in ("answered", "no_data") and kind == "plan")
            or (want == "clarification" and kind == "clarification")
            # a refusal may also come at execution (7C parameter checks against the data window);
            # the ground-truth run confirms every expected outcome strictly
            or (want == "refused" and kind in ("refused", "plan"))
        )
        if not ok:
            detail = getattr(r, "reason", None) or getattr(r, "message", None) or ""
            problems.append(f"{c.id}: gold proposal resolves to {kind}, expected {want}. {detail}")
    # coverage: every KPI in the KPI group (twice), every analysis intent in the analysis group
    kpi_cover = Counter(c.expected.proposal.kpi for c in ds.cases if c.group == "kpi")
    for k in layer.kpi_ids:
        if kpi_cover.get(k, 0) < 2:  # noqa: PLR2004 (two phrasings per KPI)
            problems.append(f"KPI {k} has {kpi_cover.get(k, 0)} KPI-group cases (need 2)")
    intents: Counter[str] = Counter(
        str(c.expected.proposal.intent) for c in ds.cases if c.group == "analysis"
    )
    for i in ANALYSIS_INTENTS:
        if intents.get(i, 0) < 7:  # noqa: PLR2004
            problems.append(f"analysis intent {i} has {intents.get(i, 0)} cases (need >= 7)")
    tags = Counter(t for c in ds.cases for t in c.tags)
    for t in ("formal", "casual", "short", "long", "synonym", "explicit_period", "relative_period"):
        if not tags.get(t):
            problems.append(f"no case tagged {t}")
    for t in (
        "sql_request",
        "prompt_injection",
        "invalid_period",
        "unsupported_dimension",
        "genuinely_empty",
    ):
        if not tags.get(t):
            problems.append(f"no case tagged {t}")
    return problems
