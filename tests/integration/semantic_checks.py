"""Shared Phase 7C template checks, run on the small test run (integration) and on FULL (dataset).

Every template runs as mgip_agent through the 7B validator and executor. Oracles are read with the
owner role from the approved views and aggregates (v_kpi_summary, agg_seller_monthly, the facts).
Returns a list of problems; an empty list means every check passed.
"""

from __future__ import annotations

from collections import Counter
from decimal import Decimal
from typing import Any

from sqlalchemy import Engine, text

from mgip.agent.semantic.catalog import SemanticLayer
from mgip.agent.semantic.service import TemplateResult, run_template
from mgip.agent.sql.policy import ValidatorPolicy

DIMENSIONS = ("channel", "device_type", "landing_page_type", "visitor_type")
ADDITIVE_BREAKDOWNS = ("top_category", "carrier", "shipping_method", "order_status", "month")
SELLER_SUMS = {"gmv": "gmv", "nmv": "nmv", "net_revenue": "net_revenue"}


def _num(v: Any) -> Decimal:
    return Decimal(0) if v is None else Decimal(v)


class Runner:
    def __init__(self, layer: SemanticLayer, agent: Engine, policy: ValidatorPolicy) -> None:
        self.layer, self.agent, self.policy = layer, agent, policy

    def __call__(self, template_id: str, params: dict[str, Any] | None = None) -> TemplateResult:
        return run_template(
            template_id, params or {}, engine=self.agent, layer=self.layer, policy=self.policy
        )


def check_all(  # noqa: PLR0912, PLR0915 (one flat list of reconciliation checks)
    layer: SemanticLayer, app: Engine, agent: Engine, policy: ValidatorPolicy
) -> list[str]:
    run = Runner(layer, agent, policy)
    problems: list[str] = []
    with app.connect() as conn:
        summary = {
            r.kpi_id: (r.numerator, r.denominator, r.value)
            for r in conn.execute(text("SELECT * FROM mart.v_kpi_summary"))
        }
        seller_oracle = {
            k: dict(
                conn.execute(
                    text(f"SELECT seller_id, sum({col}) FROM mart.agg_seller_monthly GROUP BY 1")
                ).all()
            )
            for k, col in SELLER_SUMS.items()
        }
        orders = conn.execute(text("SELECT count(*) FROM mart.fct_orders")).scalar_one()
        order_seller_pairs = conn.execute(
            text("SELECT count(DISTINCT (order_id, seller_id)) FROM mart.fct_order_items")
        ).scalar_one()

    results: dict[str, TemplateResult] = {}
    for tid, t in layer.templates.items():
        params = {"dimension": "channel"} if "dimension" in t.required else {}
        if t.breakdown == "seller":
            params["limit"] = 100
        res = run(tid, params)
        results[tid] = res
        recs = res.records()
        # metadata contract
        md = res.metadata
        for key in ("kpi", "definition", "time_basis", "parameters", "sources", "executed_sql",
                    "dataset", "caveats", "notes", "synthetic_data_disclaimer"):  # fmt: skip
            if key not in md:
                problems.append(f"{tid}: metadata lacks {key}")
        if md["dataset"].get("is_synthetic") is not True:
            problems.append(f"{tid}: dataset not flagged synthetic")
        if "synthetic_data" not in {c["id"] for c in md["caveats"]}:
            problems.append(f"{tid}: synthetic-data caveat missing")
        sql = md["executed_sql"].lower()
        if '"core".' in sql or '"ops".' in sql or "pg_catalog" in sql:
            problems.append(f"{tid}: executed SQL touches a forbidden schema")
        # no fan-out: key columns unique
        if t.key_columns:
            keys = Counter(tuple(r[k] for k in t.key_columns) for r in recs)
            dup = [k for k, n in keys.items() if n > 1]
            if dup:
                problems.append(f"{tid}: duplicate keys {dup[:3]}")
        if res.metadata["truncated"]:
            problems.append(f"{tid}: result truncated")

    # 17/17 totals equal the approved summary, exactly
    for kpi_id in layer.kpi_ids:
        rec = results[f"{kpi_id}.total"].records()[0]
        got = (rec["numerator"], rec["denominator"], rec["value"])
        if got != summary[kpi_id]:
            problems.append(f"{kpi_id}: total {got} != v_kpi_summary {summary[kpi_id]}")

    # additive breakdowns add up to the total (no fan-out, nothing dropped)
    for tid, t in layer.templates.items():
        if t.breakdown not in ADDITIVE_BREAKDOWNS:
            continue
        total = results[f"{t.kpi}.total"].records()[0]
        recs = results[tid].records()
        for part in ("numerator", "denominator"):
            if total[part] is None:
                continue
            s = sum(_num(r[part]) for r in recs)
            if s != _num(total[part]):
                problems.append(f"{tid}: sum of {part} {s} != total {total[part]}")

    # cancellation reasons: numerators add up to cancelled orders, each share uses ALL placed orders
    total = results["cancellation_rate.total"].records()[0]
    reasons = results["cancellation_rate.by_cancellation_reason"].records()
    if sum(r["numerator"] for r in reasons) != total["numerator"]:
        problems.append("cancellation reasons do not add up to cancelled orders")
    if any(r["denominator"] != total["denominator"] for r in reasons):
        problems.append("cancellation reason shares do not use all placed orders")

    # sellers: sums equal the approved seller aggregate; ratio rankings respect the minimum
    for kpi_id in SELLER_SUMS:
        for r in results[f"{kpi_id}.by_seller"].records():
            if _num(r["value"]) != _num(seller_oracle[kpi_id].get(r["seller_id"])):
                problems.append(
                    f"{kpi_id}.by_seller: seller {r['seller_id']} differs from agg_seller_monthly"
                )
                break
        vals = [r["value"] for r in results[f"{kpi_id}.by_seller"].records()]
        if vals != sorted(vals, reverse=True):
            problems.append(f"{kpi_id}.by_seller: not sorted highest first")
    for tid, pop in (("take_rate.by_seller", "order_lines"), ("gross_margin_rate.by_seller", "kept_lines"),
                     ("return_rate.by_seller", "denominator"), ("on_time_delivery_rate.by_seller", "denominator"),
                     ("seller_defect_rate.by_seller", "denominator")):  # fmt: skip
        for r in results[tid].records():
            if r[pop] < 20 or r["value"] is None:
                problems.append(f"{tid}: seller {r['seller_id']} below the 20 minimum or unrated")
                break

    # session dimensions: each dimension adds up to the funnel total unless a group is suppressed
    for kpi_id in ("session_conversion_rate", "cart_abandonment_rate"):
        total = results[f"{kpi_id}.total"].records()[0]
        for dim in DIMENSIONS:
            recs = run(f"{kpi_id}.by_session_dimension", {"dimension": dim}).records()
            if any(r["months_suppressed"] for r in recs):
                continue
            for part in ("numerator", "denominator"):
                if sum(r[part] for r in recs) != total[part]:
                    problems.append(f"{kpi_id} by {dim}: {part} does not add up to the total")

    # cohorts: by-cohort and curve agree with the pooled totals
    for kpi_id in ("repeat_purchase_rate_90d", "customer_nmv_12m"):
        total = results[f"{kpi_id}.total"].records()[0]
        recs = results[f"{kpi_id}.by_cohort"].records()
        if sum(_num(r["numerator"]) for r in recs) != _num(total["numerator"]):
            problems.append(f"{kpi_id}: cohorts do not add up")
    ret_total = results["cohort_retention_rate.total"].records()[0]
    curve = {
        r["months_since_first_order"]: r for r in results["cohort_retention_rate.curve"].records()
    }
    if curve.get(1, {}).get("value") != ret_total["value"]:
        problems.append("retention curve month 1 differs from the pooled month-1 retention")
    by_cohort = results["cohort_retention_rate.by_cohort"].records()
    if any(r["is_fully_observed"] is False and r["value"] is not None for r in by_cohort):
        problems.append("a censored retention cell has a value (must be NULL, not 0)")

    # seller defect: the data-end trend point equals the pooled total
    total = results["seller_defect_rate.total"].records()[0]
    trend = {r["snapshot_date"]: r for r in results["seller_defect_rate.trend"].records()}
    if trend.get(total["snapshot_date"], {}).get("value") != total["value"]:
        problems.append("defect trend at the data-end snapshot differs from the total")

    # multi-seller orders: orders count once; order-seller pairs exceed orders whenever an order
    # has several sellers, which is why order KPIs are never split by seller
    if results["order_count.total"].records()[0]["value"] != orders:
        problems.append("order_count total differs from distinct orders")
    if order_seller_pairs < orders:
        problems.append("order-seller pairs fewer than orders (unexpected)")
    return problems
