"""Hand-built 7C-shaped results for the Phase 9B insight rules (values hand-computed per test)."""

from __future__ import annotations

from datetime import date
from typing import Any

from mgip.agent.analysis.evidence import EvidenceBundle
from mgip.agent.intel.config import InsightConfig, default_insight_config
from mgip.agent.intel.engine import InsightEngine
from mgip.agent.intel.model import PeriodPair, RuleOutcome
from mgip.agent.semantic.service import TemplateResult
from tests.unit.agent.analysis_fixtures import D, layer, month, result, total

PAIR = PeriodPair.year_on_year(date(2025, 1, 1), date(2025, 12, 31))
Y25 = {"period_start": date(2025, 1, 1), "period_end": date(2025, 12, 31)}
Y24 = {"period_start": date(2024, 1, 1), "period_end": date(2024, 12, 31)}


def engine(cfg: InsightConfig | None = None) -> InsightEngine:
    return InsightEngine(layer(), cfg or default_insight_config())


def fresh() -> EvidenceBundle:
    return EvidenceBundle(layer().catalog.synthetic_data_disclaimer)


def detect(rule: str, results: dict[str, TemplateResult], **kw: Any) -> RuleOutcome:
    e = kw.pop("eng", None) or engine()
    return e.detect(rule, PAIR, results, kw.pop("bundle", None) or fresh())


def amount(template: str, cur: Any, prev: Any, alias: str) -> dict[str, TemplateResult]:
    return {
        f"{alias}.main": total(template, D(cur), None, D(cur), **Y25),
        f"{alias}.previous": total(template, D(prev), None, D(prev), **Y24),
    }


def rate(
    template: str, cur: tuple[Any, Any], prev: tuple[Any, Any], alias: str
) -> dict[str, TemplateResult]:
    def t(nd: tuple[Any, Any], params: dict[str, Any]) -> TemplateResult:
        n, d = D(nd[0]), D(nd[1])
        return total(template, n, d, n / d if d else None, **params)

    return {f"{alias}.main": t(cur, Y25), f"{alias}.previous": t(prev, Y24)}


def segments(
    template: str, key: str, rows: dict[str, tuple[Any, Any]], params: dict[str, Any]
) -> TemplateResult:
    out = []
    for k, (n, d) in rows.items():
        num = None if n is None else D(n)
        den = None if d is None else D(d)
        value = None if num is None or not den else num / den
        out.append({key: k, "numerator": num, "denominator": den, "value": value})
    return result(template, out, params)


def monthly(template: str, values: list[tuple[date, Any, Any]], **flags: Any) -> TemplateResult:
    rows = []
    for m, n, d in values:
        rows.append({"month_start": m, "numerator": D(n), "denominator": D(d),
                     "value": D(n) / D(d), **flags})  # fmt: skip
    first, last = values[0][0], values[-1][0]
    return result(template, rows, {"month_from": first, "month_to": last})


def sellers(values: list[int], scope: int, params: dict[str, Any]) -> TemplateResult:
    rows = [
        {"seller_id": 100 + i, "seller_name": f"Seller {100 + i}", "numerator": D(v),
         "denominator": None, "value": D(v), "order_lines": 50, "sellers_in_scope": scope}
        for i, v in enumerate(values)
    ]  # fmt: skip
    return result("gmv.by_seller", rows, {**params, "limit": 100, "sort": "highest"})


__all__ = ["PAIR", "Y24", "Y25", "D", "month"]
