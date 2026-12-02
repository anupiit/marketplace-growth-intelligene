"""Structured-output schemas the LLM must fill (Phase 7E).

The model *proposes*; deterministic code (``mgip.agent.graph.intent``) validates every field against
the Phase 7C catalog and template registry. The schemas contain no SQL, table or column fields, so
the model has no way to name a database object. Strings are bounded; unknown fields are rejected.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

Intent = Literal[
    "kpi_definition",  # what does a KPI mean / how is it calculated
    "kpi_value",  # the value of one KPI (optionally for one filter value)
    "compare_periods",  # KPI in period A vs period B
    "trend",  # KPI over time
    "ranking",  # top / bottom N by a dimension
    "contribution",  # shares of a dimension in a KPI
    "explain_change",  # where a KPI changed between two periods, by a dimension
    "clarify",  # the question is genuinely ambiguous
    "unsupported",  # outside the approved KPIs and data
]
Breakdown = Literal[
    "top_category",
    "seller",
    "order_status",
    "cancellation_reason",
    "carrier",
    "shipping_method",
    "session_dimension",
    "cohort",
    "month",
]


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class PeriodProposal(_Strict):
    start: str = Field(description="ISO date YYYY-MM-DD, first day included", max_length=10)
    end: str = Field(description="ISO date YYYY-MM-DD, last day included", max_length=10)


class IntentProposal(_Strict):
    """The model's reading of the question. Every field is re-validated by code."""

    intent: Intent
    kpi: str | None = Field(default=None, max_length=80, description="KPI id or name as asked")
    breakdown: Breakdown | None = None
    period: PeriodProposal | None = None
    comparison_period: PeriodProposal | None = Field(
        default=None,
        description="the earlier / reference period for compare_periods and explain_change",
    )
    grain: Literal["month", "quarter"] | None = None
    order: Literal["top", "bottom"] | None = None
    n: int | None = Field(default=None, description="number of ranked items")
    top_category: str | None = Field(default=None, max_length=64)
    seller_id: int | None = None
    session_dimension: (
        Literal["channel", "device_type", "landing_page_type", "visitor_type"] | None
    ) = None
    dimension_value: str | None = Field(default=None, max_length=64)
    months_since_first_order: int | None = None
    snapshot_date: str | None = Field(default=None, max_length=10)
    unsupported_reason: str | None = Field(default=None, max_length=300)


class NarrativeDraft(_Strict):
    """Wording only. Numbers, names, periods and ranks appear as {{evidence}} placeholders."""

    direct_answer: str = Field(max_length=600)
    findings: list[str] = Field(default_factory=list, max_length=12)
    caveat_ids: list[str] = Field(default_factory=list, max_length=20)
