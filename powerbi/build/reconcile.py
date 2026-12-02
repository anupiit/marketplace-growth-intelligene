"""KPI reconciliation for the Power BI model (run as the read-only BI role).

Part A: each reconciliation measure's DAX logic is re-expressed in SQL over the SAME imported mart
objects and columns, then compared with the approved PostgreSQL values (mart.v_kpi_summary).
This proves the measure definitions; DAX compilation itself is checked when Power BI Desktop opens
the project.
Part B: expected values for filtered scenarios (one month, one category, one seller), to be compared
with the report cards after refresh. Writes docs/POWERBI_RECONCILIATION.md.
    python powerbi/build/reconcile.py
"""

from __future__ import annotations

import sys
from decimal import Decimal
from pathlib import Path

from sqlalchemy import text

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from mgip.db import get_engine  # noqa: E402

TOL = Decimal("1e-6")
# DAX measure (all filters removed) re-expressed in SQL on the imported objects
EMULATED = {
    "gmv": "SELECT sum(gross_value) FROM mart.fct_order_items",
    "nmv": "SELECT sum(nmv_amount) FROM mart.fct_order_items",
    "net_revenue": "SELECT sum(net_revenue_amount) FROM mart.fct_order_items",
    "take_rate": "SELECT sum(net_revenue_amount) / sum(nmv_amount) FROM mart.fct_order_items",
    "order_count": "SELECT count(DISTINCT order_id) FROM mart.fct_order_items",
    "aov": "SELECT sum(line_total) FILTER (WHERE NOT is_cancelled_order) / "
    "count(DISTINCT order_id) FILTER (WHERE NOT is_cancelled_order) FROM mart.fct_order_items",
    "session_conversion_rate": "SELECT sum(converted_sessions)::numeric / sum(eligible_sessions) FROM mart.bi_sessions_daily",
    "cart_abandonment_rate": "SELECT sum(abandoned_cart_sessions)::numeric / sum(cart_sessions) FROM mart.bi_sessions_daily",
    "repeat_purchase_rate_90d": "SELECT sum(repeat_customers)::numeric / sum(eligible_customers) FROM mart.v_kpi_repeat_purchase_90d",
    "cohort_retention_rate": "SELECT sum(active_customers)::numeric / sum(cohort_size) FROM mart.v_kpi_cohort_retention "
    "WHERE months_since_first_order = 1 AND is_fully_observed",
    "customer_nmv_12m": "SELECT sum(nmv_12m_total) / sum(eligible_customers) FROM mart.v_kpi_customer_nmv_12m",
    "gross_margin_rate": "SELECT sum(line_total - cogs_amount) FILTER (WHERE is_kept_line) / "
    "sum(line_total) FILTER (WHERE is_kept_line) FROM mart.fct_order_items",
    "cancellation_rate": "SELECT count(DISTINCT order_id) FILTER (WHERE is_cancelled_order)::numeric / "
    "count(DISTINCT order_id) FROM mart.fct_order_items",
    "return_rate": "SELECT count(*) FILTER (WHERE is_return_mature AND has_return_request)::numeric / "
    "count(*) FILTER (WHERE is_return_mature) FROM mart.fct_order_items",
    "on_time_delivery_rate": "SELECT count(*) FILTER (WHERE is_on_time)::numeric / count(*) FILTER (WHERE is_due) "
    "FROM mart.fct_shipments",
    "avg_delivery_days": "SELECT sum(delivery_days) FILTER (WHERE is_delivered) / count(*) FILTER (WHERE is_delivered) "
    "FROM mart.fct_shipments",
    "seller_defect_rate": "SELECT sum(defect_lines)::numeric / sum(rule_window_lines) FROM mart.bi_seller_risk_latest "
    "WHERE has_sufficient_data",
}

# Part B: card values per scenario (the report applies the same filters)
LINES = (
    "SELECT sum(i.gross_value) gmv, sum(i.nmv_amount) nmv, sum(i.net_revenue_amount) net_revenue, "
    "count(DISTINCT i.order_id) orders, sum(i.line_total) FILTER (WHERE NOT i.is_cancelled_order) / "
    "nullif(count(DISTINCT i.order_id) FILTER (WHERE NOT i.is_cancelled_order), 0) aov, "
    "sum(i.net_revenue_amount) / nullif(sum(i.nmv_amount), 0) take_rate "
    "FROM mart.fct_order_items i JOIN mart.dim_product p USING (product_id) WHERE {w}"
)
SESS = (
    "SELECT sum(converted_sessions)::numeric / nullif(sum(eligible_sessions), 0) FROM mart.bi_sessions_daily "
    "WHERE {w}"
)
SHIP = (
    "SELECT count(*) FILTER (WHERE is_on_time)::numeric / nullif(count(*) FILTER (WHERE is_due), 0) "
    "FROM mart.fct_shipments WHERE {w}"
)


def fmt(v: object) -> str:
    if v is None:
        return "BLANK"
    d = Decimal(str(v))
    if d == d.to_integral_value() and abs(d) >= 10:
        return f"{d:,.0f}"
    return f"{d:,.2f}" if abs(d) >= 10 else f"{d:.6f}"


def main() -> int:
    lines: list[str] = []
    ok = True
    with get_engine("bi").connect() as c:
        ref = {r.kpi_id: r for r in c.execute(text("SELECT * FROM mart.v_kpi_summary")).all()}
        rows = []
        for kpi, sql in EMULATED.items():
            emu = Decimal(str(c.execute(text(sql)).scalar_one()))
            approved = Decimal(str(ref[kpi].value))
            diff = emu - approved
            match = abs(diff) <= TOL * max(Decimal(1), abs(approved))
            ok &= match
            rows.append((kpi, approved, emu, diff, "match" if match else "MISMATCH"))
        missing = set(ref) - set(EMULATED)
        ok &= not missing
        top_seller = c.execute(
            text(
                "SELECT s.seller_id, s.seller_name FROM mart.fct_order_items i JOIN mart.dim_seller s USING (seller_id) "
                "GROUP BY 1, 2 ORDER BY sum(i.nmv_amount) DESC LIMIT 1"
            )
        ).one()
        scenarios = [
            ("All data (no filters)", "true", "true", "true"),
            (
                "Order/session/promised month = Jun 2025",
                "i.order_date >= DATE '2025-06-01' AND i.order_date < DATE '2025-07-01'",
                "session_date >= DATE '2025-06-01' AND session_date < DATE '2025-07-01'",
                "promised_delivery_date >= DATE '2025-06-01' AND promised_delivery_date < DATE '2025-07-01'",
            ),
            ("Category = electronics", "p.top_category_name = 'electronics'", None, None),
            (
                f"Seller = {top_seller.seller_name} #{top_seller.seller_id}",
                f"i.seller_id = {top_seller.seller_id}",
                None,
                f"seller_id = {top_seller.seller_id}",
            ),
        ]
        scen_rows = []
        for label, w_lines, w_sess, w_ship in scenarios:
            v = c.execute(text(LINES.format(w=w_lines))).one()
            conv = c.execute(text(SESS.format(w=w_sess))).scalar_one() if w_sess else None
            ontime = c.execute(text(SHIP.format(w=w_ship))).scalar_one() if w_ship else None
            scen_rows.append(
                (label, v.gmv, v.nmv, v.net_revenue, v.orders, v.aov, v.take_rate, conv, ontime)
            )

    lines += [
        "# Power BI KPI Reconciliation",
        "",
        "> SYNTHETIC data. Generated by `powerbi/build/reconcile.py` (connected as `mgip_bi`).",
        "",
        "## A. Measure definitions vs approved PostgreSQL KPIs (all 17)",
        "",
        "Each Power BI reconciliation measure's DAX logic, re-expressed in SQL over the **same imported mart "
        "objects and columns**, compared with `mart.v_kpi_summary`. Tolerance: 1e-6 relative "
        "(Power BI stores money as Fixed Decimal and rates as Double).",
        "",
        "| KPI | Approved (SQL) | Measure logic (SQL emulation) | Difference | Status |",
        "|---|---:|---:|---:|---|",
    ]
    lines += [f"| {k} | {fmt(a)} | {fmt(e)} | {d:.2e} | {s} |" for k, a, e, d, s in rows]
    lines += [
        "",
        f"Result: **{sum(r[4] == 'match' for r in rows)}/17 match**."
        + (" Missing: " + ", ".join(sorted(missing)) if missing else ""),
        "",
        "In Power BI, the **KPI Check** page shows the same comparison computed by the DAX measures themselves "
        "(all report filters removed). After the first refresh every row must read `match`.",
        "",
        "## B. Expected card values for filtered scenarios (check after refresh)",
        "",
        "Set the slicers as described and compare the Executive Overview cards. BLANK = the measure is "
        "deliberately blank under that filter (not attributable).",
        "",
        "| Scenario | GMV | NMV | Net revenue | Orders | AOV | Take rate | Session conversion | On-time delivery |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    lines += ["| " + " | ".join([r[0], *(fmt(x) for x in r[1:])]) + " |" for r in scen_rows]
    lines += [
        "",
        "Note: on the Executive page the date slicer filters orders by order date, sessions by session date "
        "and shipments by promised date (each fact's approved period date), exactly as in scenario 2.",
        "",
    ]
    out = ROOT / "docs" / "POWERBI_RECONCILIATION.md"
    out.write_text("\n".join(lines), encoding="utf-8")
    for k, a, e, d, s in rows:
        print(f"  {k:<26} approved={fmt(a):>16} emulated={fmt(e):>16} diff={d:.1e} {s}")
    print(
        f"{sum(r[4] == 'match' for r in rows)}/17 match; scenarios written to {out.relative_to(ROOT)}"
    )
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
