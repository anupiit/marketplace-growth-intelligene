"""Business semantic layer of the AI Business Analyst (Phase 7C).

Three sources, one view:
  * ``config/kpi_definitions.yaml``       the APPROVED definitions (meaning, formula, ...)
  * ``config/agent_business_catalog.yaml`` analyst context: aliases, formats, time bases, concepts,
                                           mandatory caveats, unsupported combinations, examples
  * ``config/agent_query_templates/``     approved SQL templates (sources, breakdowns, filters)

The business catalog may not carry definitional fields: they are merged from the KPI catalog, so
a KPI can never be redefined for the analyst. Everything is cross-validated at load (fails
closed). The layer is independent of any LLM.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator

from mgip.agent.errors import AgentError, ErrorCode
from mgip.agent.semantic.templates import (
    DEFAULT_TEMPLATES_DIR,
    PARAMS,
    QueryTemplate,
    load_templates,
)
from mgip.agent.sql.policy import Allowlist, load_allowlist
from mgip.analytics.kpi_catalog import KpiCatalog, KpiDefinition, load_kpi_catalog
from mgip.config.settings import PROJECT_ROOT
from mgip.exceptions import ConfigError

DEFAULT_CATALOG_PATH = PROJECT_ROOT / "config" / "agent_business_catalog.yaml"

# Concepts the analyst must always know (Phase 7C brief, section 2)
REQUIRED_CONCEPTS = frozenset(
    {
        "gmv_nmv_net_revenue",
        "rule_tier_vs_ml_probability",
        "observed_vs_forward_churn",
        "restated_vs_point_in_time",
        "censored_vs_zero_retention",
        "blank_vs_zero",
        "seller_min_20_lines",
        "session_attribution_limits",
        "multi_seller_grain",
        "synthetic_data",
    }
)
# Fields owned by config/kpi_definitions.yaml; the business catalog must never restate them.
DEFINITION_FIELDS = frozenset(KpiDefinition.model_fields) - {"id"}
UNIT_STYLE = {"currency": "currency", "ratio": "percent", "count": "integer", "days": "number"}
# filter / breakdown names a template exposes for an unsupported-dimension name
DIMENSION_NAMES: dict[str, frozenset[str]] = {
    "seller_id": frozenset({"seller", "seller_id"}),
    "top_category": frozenset({"top_category"}),
    "month": frozenset({"month"}),
}


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class Format(_Strict):
    style: Literal["currency", "percent", "integer", "number"]
    currency: str | None = None
    decimals: int = Field(default=0, ge=0, le=6)
    suffix: str | None = None


class TimeBasis(_Strict):
    period_date: str
    description: str = Field(min_length=1)


class Concept(_Strict):
    id: str = Field(pattern=r"^[a-z][a-z0-9_]*$")
    title: str = Field(min_length=1)
    explanation: str = Field(min_length=1)
    mandatory_caveat: str = Field(min_length=1)
    applies_to: Literal["all"] | tuple[str, ...]


class Unsupported(_Strict):
    kpis: tuple[str, ...] = Field(min_length=1)
    dimensions: tuple[str, ...] = Field(min_length=1)
    reason: str = Field(min_length=1)


class KpiContext(_Strict):
    aliases: tuple[str, ...] = Field(min_length=1)
    format: Format
    time_basis: str
    null_vs_zero: str = Field(min_length=1)
    minimum_population: str = Field(min_length=1)
    limitations: tuple[str, ...] = Field(min_length=1)
    concepts: tuple[str, ...] = Field(min_length=1)
    example_questions: tuple[str, ...] = Field(min_length=2)

    @field_validator("aliases")
    @classmethod
    def _lower(cls, v: tuple[str, ...]) -> tuple[str, ...]:
        bad = [a for a in v if a != a.strip().lower() or not a]
        if bad:
            raise ValueError(f"aliases must be lower-case and trimmed: {bad}")
        return v


class BusinessCatalog(_Strict):
    version: int
    kpi_catalog_version: int
    synthetic_data_disclaimer: str = Field(min_length=1)
    time_bases: dict[str, TimeBasis]
    breakdowns: dict[str, str]
    concepts: tuple[Concept, ...]
    unsupported: tuple[Unsupported, ...]
    kpis: dict[str, KpiContext]


def _read_catalog(path: Path) -> BusinessCatalog:
    try:
        raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError) as exc:
        raise ConfigError(f"cannot read business catalog {path}: {exc}") from exc
    if isinstance(raw, dict):
        for kpi_id, card in (raw.get("kpis") or {}).items():
            restated = sorted(DEFINITION_FIELDS & set(card or {}))
            if restated:
                raise ConfigError(
                    f"business catalog must not redefine KPI {kpi_id}: {restated} "
                    "belong to config/kpi_definitions.yaml"
                )
    try:
        return BusinessCatalog.model_validate(raw)
    except ValidationError as exc:
        raise ConfigError(f"invalid business catalog {path}: {exc}") from exc


@dataclass(frozen=True)
class SemanticLayer:
    kpi_catalog: KpiCatalog
    catalog: BusinessCatalog
    templates: dict[str, QueryTemplate]

    # ---------------------------------------------------------------- lookup
    @property
    def kpi_ids(self) -> tuple[str, ...]:
        return self.kpi_catalog.ids

    def definition(self, kpi_id: str) -> KpiDefinition:
        return self.kpi_catalog.get(kpi_id)

    def context(self, kpi_id: str) -> KpiContext:
        return self.catalog.kpis[kpi_id]

    def find_kpi(self, text: str) -> str | None:
        """Exact (case-insensitive) alias or id match; no fuzzy matching."""
        needle = " ".join(text.strip().lower().replace("_", " ").split())
        for kpi_id, ctx in self.catalog.kpis.items():
            if needle == kpi_id.replace("_", " ") or needle in ctx.aliases:
                return kpi_id
        return None

    def templates_for(self, kpi_id: str) -> tuple[QueryTemplate, ...]:
        return tuple(t for t in self.templates.values() if t.kpi == kpi_id)

    def concepts_for(self, kpi_id: str) -> tuple[Concept, ...]:
        return tuple(
            c for c in self.catalog.concepts if c.applies_to == "all" or kpi_id in c.applies_to
        )

    def caveats_for(self, kpi_id: str) -> list[dict[str, str]]:
        return [{"id": c.id, "text": c.mandatory_caveat} for c in self.concepts_for(kpi_id)]

    def unsupported_reason(self, kpi_id: str, names: Iterable[str]) -> str | None:
        wanted = set(names)
        for u in self.catalog.unsupported:
            if kpi_id in u.kpis and wanted & set(u.dimensions):
                return u.reason
        return None

    def select_template(
        self, kpi_id: str, breakdown: str = "total", filters: Iterable[str] = ()
    ) -> QueryTemplate:
        """The approved template for (KPI, breakdown) that accepts these filters, or AgentError."""
        if kpi_id not in self.catalog.kpis:
            raise AgentError(ErrorCode.E_UNSUPPORTED, f"unknown KPI '{kpi_id}'")
        filters = tuple(filters)
        candidates = [t for t in self.templates_for(kpi_id) if t.breakdown == breakdown]
        if not candidates:
            reason = self.unsupported_reason(
                kpi_id, [breakdown, *DIMENSION_ALIASES.get(breakdown, ())]
            )
            offered = ", ".join(sorted(t.breakdown for t in self.templates_for(kpi_id)))
            raise AgentError(
                ErrorCode.E_UNSUPPORTED,
                reason or f"no approved '{breakdown}' breakdown for {kpi_id}; available: {offered}",
            )
        template = candidates[0]
        rejected = [f for f in filters if f not in template.params]
        if rejected:
            reason = self.unsupported_reason(kpi_id, rejected)
            raise AgentError(
                ErrorCode.E_UNSUPPORTED,
                reason
                or f"{template.id} does not accept {', '.join(rejected)}; "
                f"accepted: {', '.join(template.params) or 'none'}",
            )
        return template

    def kpi_card(self, kpi_id: str) -> dict[str, Any]:
        """Everything the analyst knows about one KPI (definition merged, never restated)."""
        d, ctx = self.definition(kpi_id), self.context(kpi_id)
        ts = self.templates_for(kpi_id)
        return {
            "id": d.id,
            "name": d.name,
            "aliases": list(ctx.aliases),
            "business_meaning": d.business_meaning,
            "formula": d.formula,
            "aggregation": d.aggregation,
            "numerator": d.numerator,
            "denominator": d.denominator,
            "unit": d.unit,
            "format": ctx.format.model_dump(exclude_none=True),
            "direction": d.direction,
            "grain": d.grain,
            "period_date": d.period_date,
            "time_basis": {
                "id": ctx.time_basis,
                **self.catalog.time_bases[ctx.time_basis].model_dump(),
            },
            "null_handling": d.null_handling,
            "null_vs_zero": ctx.null_vs_zero,
            "minimum_population": ctx.minimum_population,
            "edge_cases": list(d.edge_cases),
            "limitations": list(ctx.limitations),
            "source_views": sorted({s for t in ts for s in t.sources}),
            "breakdowns": [t.breakdown for t in ts],
            "filters": sorted({p for t in ts for p in t.params}),
            "templates": [t.id for t in ts],
            "unsupported": [
                {"dimensions": list(u.dimensions), "reason": u.reason}
                for u in self.catalog.unsupported
                if kpi_id in u.kpis
            ],
            "caveats": self.caveats_for(kpi_id),
            "example_questions": list(ctx.example_questions),
        }


# unsupported-dimension names that a breakdown corresponds to (used for refusal reasons)
DIMENSION_ALIASES: dict[str, tuple[str, ...]] = {
    "seller": ("seller_id",),
    "top_category": ("top_category",),
    "month": ("month",),
    "session_dimension": ("channel", "device_type", "landing_page_type", "visitor_type"),
    "session_dimension_month": ("channel", "device_type", "landing_page_type", "visitor_type"),
}


def _validate(  # noqa: PLR0912, PLR0915 (one flat list of cross-checks)
    kpis: KpiCatalog, cat: BusinessCatalog, templates: dict[str, QueryTemplate], allow: Allowlist
) -> None:
    errors: list[str] = []
    ids = set(kpis.ids)
    if set(cat.kpis) != ids:
        errors.append(
            "business catalog KPIs differ from the KPI catalog: "
            f"missing {sorted(ids - set(cat.kpis))}, extra {sorted(set(cat.kpis) - ids)}"
        )
    if cat.kpi_catalog_version != kpis.version:
        errors.append(
            f"kpi_catalog_version {cat.kpi_catalog_version} != KPI catalog {kpis.version}"
        )
    concept_ids = [c.id for c in cat.concepts]
    if len(set(concept_ids)) != len(concept_ids):
        errors.append("duplicate concept ids")
    missing = REQUIRED_CONCEPTS - set(concept_ids)
    if missing:
        errors.append(f"required concepts missing: {sorted(missing)}")
    for c in cat.concepts:
        if c.applies_to != "all" and not set(c.applies_to) <= ids:
            errors.append(
                f"concept {c.id} applies to unknown KPIs {sorted(set(c.applies_to) - ids)}"
            )
    seen_alias: dict[str, str] = {}
    min_lines = kpis.shared_definitions.min_seller_lines_for_rate
    if PARAMS["min_population"].minimum != min_lines:
        errors.append(f"min_population floor must equal min_seller_lines_for_rate ({min_lines})")
    for kpi_id, ctx in cat.kpis.items():
        if kpi_id not in ids:
            continue
        d = kpis.get(kpi_id)
        for a in ctx.aliases:
            if a in seen_alias and seen_alias[a] != kpi_id:
                errors.append(f"alias '{a}' used by {seen_alias[a]} and {kpi_id}")
            seen_alias[a] = kpi_id
        if UNIT_STYLE[d.unit] != ctx.format.style:
            errors.append(f"{kpi_id}: format {ctx.format.style} does not fit unit {d.unit}")
        basis = cat.time_bases.get(ctx.time_basis)
        if basis is None:
            errors.append(f"{kpi_id}: unknown time basis {ctx.time_basis}")
        elif basis.period_date != d.period_date:
            errors.append(
                f"{kpi_id}: time basis {ctx.time_basis} != KPI period date {d.period_date}"
            )
        applying = {c.id for c in cat.concepts if c.applies_to == "all" or kpi_id in c.applies_to}
        if set(ctx.concepts) != applying:
            errors.append(
                f"{kpi_id}: concepts {sorted(ctx.concepts)} != applying {sorted(applying)}"
            )
        own = [t for t in templates.values() if t.kpi == kpi_id]
        if not any(t.breakdown == "total" for t in own):
            errors.append(f"{kpi_id}: no 'total' template")
    for u in cat.unsupported:
        if not set(u.kpis) <= ids:
            errors.append(f"unsupported entry names unknown KPIs {sorted(set(u.kpis) - ids)}")
        for kpi_id in u.kpis:
            for t in (t for t in templates.values() if t.kpi == kpi_id):
                exposed = {t.breakdown, *t.params}
                for dim in u.dimensions:
                    if exposed & DIMENSION_NAMES.get(dim, frozenset({dim})):
                        errors.append(f"{t.id} offers '{dim}', which is unsupported for {kpi_id}")
    for t in templates.values():
        if t.kpi not in ids:
            errors.append(f"{t.id}: unknown KPI")
        if t.breakdown not in cat.breakdowns:
            errors.append(f"{t.id}: breakdown '{t.breakdown}' is not in the catalog vocabulary")
        outside = set(t.sources) - set(allow.objects)
        if outside:
            errors.append(f"{t.id}: sources not on the agent allowlist: {sorted(outside)}")
    if errors:
        raise ConfigError("semantic layer is inconsistent:\n  - " + "\n  - ".join(errors))


def load_semantic_layer(
    catalog_path: Path = DEFAULT_CATALOG_PATH,
    templates_dir: Path = DEFAULT_TEMPLATES_DIR,
    kpi_catalog: KpiCatalog | None = None,
    allow: Allowlist | None = None,
) -> SemanticLayer:
    kpis = kpi_catalog or load_kpi_catalog()
    cat = _read_catalog(catalog_path)
    templates = load_templates(templates_dir)
    _validate(kpis, cat, templates, allow or load_allowlist())
    return SemanticLayer(kpi_catalog=kpis, catalog=cat, templates=templates)


@lru_cache(maxsize=1)
def get_semantic_layer() -> SemanticLayer:
    """The validated default layer (cached; configuration is read once per process)."""
    return load_semantic_layer()


# ------------------------------------------------------------------------------ documentation
DOC_PATH = PROJECT_ROOT / "docs" / "AGENT_SEMANTIC_LAYER.md"


def _cell(text: object) -> str:
    return " ".join(str(text).split()).replace("|", r"\|")


def render_markdown(layer: SemanticLayer) -> str:
    """Deterministic reference of the semantic layer (docs/AGENT_SEMANTIC_LAYER.md, in sync)."""
    cat = layer.catalog
    out: list[str] = [
        "# AI Analyst: Business Semantic Layer (Phase 7C)",
        "",
        "> Generated by `mgip.agent.semantic.catalog.render_markdown` from "
        "`config/kpi_definitions.yaml`, `config/agent_business_catalog.yaml` and "
        "`config/agent_query_templates/`. Do not edit by hand; a unit test keeps it in sync.",
        "",
        f"> {_cell(cat.synthetic_data_disclaimer)}",
        "",
        "Definitions (meaning, formula, numerator, denominator, NULL handling) are the approved "
        "ones from `config/kpi_definitions.yaml`; the business catalog adds analyst context only "
        "and is rejected if it tries to redefine a KPI.",
        "",
        "## Business concepts and mandatory caveats",
        "",
        "| Concept | Explanation | Mandatory caveat | Applies to |",
        "|---|---|---|---|",
    ]
    for c in cat.concepts:
        applies = "all KPIs" if c.applies_to == "all" else ", ".join(c.applies_to)
        out.append(
            f"| **{_cell(c.title)}** (`{c.id}`) | {_cell(c.explanation)} | "
            f"{_cell(c.mandatory_caveat)} | {applies} |"
        )
    out += ["", "## Time bases", "", "| Id | Period date | Interpretation |", "|---|---|---|"]
    for k, b in cat.time_bases.items():
        out.append(f"| `{k}` | `{b.period_date}` | {_cell(b.description)} |")
    out += ["", "## KPIs", ""]
    for kpi_id in layer.kpi_ids:
        card = layer.kpi_card(kpi_id)
        fmt = card["format"]
        rows = [
            ("Aliases", ", ".join(f"`{a}`" for a in card["aliases"])),
            ("Business meaning", card["business_meaning"]),
            ("Formula", f"`{card['formula']}`"),
            ("Numerator", card["numerator"]),
            ("Denominator", card["denominator"] or "none (a sum or count)"),
            (
                "Unit and format",
                f"{card['unit']}; " + ", ".join(f"{k}={v}" for k, v in fmt.items()),
            ),
            ("Direction", card["direction"]),
            ("Grain", card["grain"]),
            (
                "Time interpretation",
                f"`{card['time_basis']['id']}`: {card['time_basis']['description']}",
            ),
            ("NULL handling (approved)", card["null_handling"]),
            ("NULL versus zero", card["null_vs_zero"]),
            ("Minimum population", card["minimum_population"]),
            ("Source views", ", ".join(f"`mart.{s}`" for s in card["source_views"])),
            ("Breakdowns", ", ".join(f"`{b}`" for b in card["breakdowns"])),
            ("Filters", ", ".join(f"`{f}`" for f in card["filters"])),
            ("Edge cases (approved)", "; ".join(card["edge_cases"])),
            ("Analyst limitations", "; ".join(card["limitations"])),
            (
                "Not supported",
                "; ".join(
                    f"{', '.join(u['dimensions'])}: {u['reason']}" for u in card["unsupported"]
                )
                or "none",
            ),
            ("Mandatory caveats", ", ".join(f"`{c['id']}`" for c in card["caveats"])),
            ("Example questions", " / ".join(card["example_questions"])),
        ]
        out += [f"### {card['name']} (`{kpi_id}`)", "", "| | |", "|---|---|"]
        out += [f"| {k} | {_cell(v)} |" for k, v in rows]
        out.append("")
    out += [
        "## Query templates",
        "",
        "| Template | KPI | Breakdown | Sources | Parameters | Key columns |",
        "|---|---|---|---|---|---|",
    ]
    for t in sorted(layer.templates.values(), key=lambda t: (layer.kpi_ids.index(t.kpi), t.id)):
        params = ", ".join(f"`{p}`{'*' if p in t.required else ''}" for p in t.params) or "none"
        out.append(
            f"| `{t.id}` | `{t.kpi}` | `{t.breakdown}` | "
            f"{', '.join(f'`mart.{s}`' for s in t.sources)} | {params} | "
            f"{', '.join(f'`{k}`' for k in t.key_columns) or 'one row'} |"
        )
    out += [
        "",
        "`*` = required. Every template returns `numerator`, `denominator` and `value`.",
        "",
    ]
    out += [
        "## Parameters",
        "",
        "| Name | Type | Default | Range / values | Meaning |",
        "|---|---|---|---|---|",
    ]
    for p in PARAMS.values():
        rng = (
            ", ".join(p.choices)
            if p.choices
            else (f"{p.minimum}..{p.maximum}" if p.minimum is not None else "")
        )
        default = "" if p.default is None else str(p.default)
        out.append(f"| `{p.name}` | {p.kind} | {default} | {rng} | {_cell(p.description)} |")
    out += [
        "",
        "## Unsupported combinations (refused with this reason)",
        "",
        "| KPIs | Dimensions | Reason |",
        "|---|---|---|",
    ]
    for u in cat.unsupported:
        out.append(f"| {', '.join(u.kpis)} | {', '.join(u.dimensions)} | {_cell(u.reason)} |")
    out.append("")
    return "\n".join(out)
