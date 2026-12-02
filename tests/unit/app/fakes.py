"""Offline backend for UI tests (Phase 7F): the REAL AnalystBackend and 7E graph over a fake runner.

``fake_runner`` builds 7C-shaped results for any approved template from its key columns, with exact
decimals. Guided questions therefore run the genuine resolve -> analyze -> verify -> compose pipeline,
without a database and without a language model.
"""

from __future__ import annotations

from datetime import date
from decimal import Decimal
from typing import Any

from mgip.agent.errors import AgentError
from mgip.agent.graph.workflow import Analyst, DatasetWindow
from mgip.agent.llm.fake import FakeGateway
from mgip.agent.semantic.service import TemplateResult
from mgip.app.services.backend import AnalystBackend
from tests.unit.agent.analysis_fixtures import layer, result

WINDOW = DatasetWindow("2023-01-01", "2026-01-01", True)
SHARED = {"cancellation_reason"}
VALUES: dict[str, list[Any]] = {
    "top_category": ["electronics", "fashion", "home_kitchen"],
    "seller_id": [101, 102, 103],
    "carrier": ["carrier_a", "carrier_b"],
    "shipping_method": ["express", "standard"],
    "order_status": ["delivered", "cancelled"],
    "cancellation_reason": ["out_of_stock", "payment_failed"],
    "dimension_value": ["direct", "email"],
    "month_start": [date(2024 + (m - 1) // 12, (m - 1) % 12 + 1, 1) for m in range(1, 25)],
    "cohort_month": [date(2023 + (m - 1) // 12, (m - 1) % 12 + 1, 1) for m in range(1, 25)],
    "snapshot_date": [date(2025, m, 1) for m in range(1, 13)],
    "months_since_first_order": list(range(1, 13)),
}


class FakeRunner:
    def __init__(self, seller_name: str = "Seller {}", fail: Exception | None = None) -> None:
        self.calls: list[tuple[str, dict[str, Any]]] = []
        self.seller_name, self.fail = seller_name, fail

    def __call__(self, template_id: str, params: dict[str, Any]) -> TemplateResult:
        self.calls.append((template_id, dict(params)))
        if self.fail is not None:
            raise self.fail
        t = layer().templates[template_id]
        if params.get("top_category") == "no_such_category":
            return result(
                template_id,
                [],
                params,
                columns=(*t.key_columns, "numerator", "denominator", "value"),
            )
        additive = layer().definition(t.kpi).denominator is None or t.breakdown in SHARED
        keys = [k for k in t.key_columns if k in VALUES]
        n = 1 if not keys else len(VALUES[keys[0]])
        if "seller_id" in params:
            n = 1
        rows = []
        for i in range(n):
            num = (
                Decimal(100 + 7 * i) if additive and t.breakdown not in SHARED else Decimal(10 + i)
            )
            den = None if additive and t.breakdown not in SHARED else Decimal(100)
            value = num if den is None else num / den
            row: dict[str, Any] = {"numerator": num, "denominator": den, "value": value}
            for k in keys:
                row[k] = params.get(k, VALUES[k][i % len(VALUES[k])])
            if "seller_id" in t.key_columns:
                row["seller_name"] = self.seller_name.format(row["seller_id"])
                row["sellers_in_scope"] = n
            row.update(is_refund_mature=True, is_fully_observed=True, is_suppressed=False,
                       months_suppressed=0, months_included=1, risk_tier="medium",
                       window_start=date(2025, 9, 3), window_end=date(2025, 12, 2), order_lines=50,
                       kept_lines=40, median_delivery_days=3.0, p90_delivery_days=6.0)  # fmt: skip
            rows.append(row)
        return result(template_id, rows, params)


def fake_backend(
    runner: FakeRunner | None = None,
    live: Any = None,
    *,
    followups: bool = False,
    insights: bool = False,
) -> AnalystBackend:
    from mgip.agent.intel.engine import InsightEngine  # noqa: PLC0415
    from mgip.agent.intel.followups import FollowUpGenerator  # noqa: PLC0415

    run = runner or FakeRunner()
    base = Analyst(
        layer=layer(), gateway=FakeGateway(), runner=run, dataset=lambda: WINDOW, audit=None,
        followups=FollowUpGenerator(layer()) if followups else None,  # Phase 9D (opt-in)
        insights=InsightEngine(layer()) if insights else None,  # Phase 9B/9E (opt-in)
    )  # fmt: skip

    def no_llm() -> Any:
        if live is None:
            from mgip.exceptions import ConfigError  # noqa: PLC0415

            raise ConfigError("ANTHROPIC_API_KEY is not set")
        return live

    backend = AnalystBackend(base, live_gateway_factory=no_llm)
    backend.runner = run  # type: ignore[attr-defined]  (tests inspect the calls)
    return backend


def failing_backend(exc: AgentError) -> AnalystBackend:
    return fake_backend(FakeRunner(fail=exc))
