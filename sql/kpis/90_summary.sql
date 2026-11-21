-- =============================================================================================
-- v_kpi_summary: one row per KPI in config/kpi_definitions.yaml, over the whole observed dataset.
-- Every value is computed straight from facts (not from agg_daily_kpis), so the daily aggregate
-- can be reconciled against it independently. population describes the exact scope used.
-- =============================================================================================
CREATE OR REPLACE VIEW mart.v_kpi_summary AS
WITH p AS (SELECT * FROM mart.kpi_params),
o AS (
    SELECT count(*) AS orders, count(*) FILTER (WHERE NOT is_cancelled) AS nc_orders,
           count(*) FILTER (WHERE is_cancelled) AS cancelled,
           sum(gmv) AS gmv, sum(nmv) AS nmv, sum(net_revenue) AS net_revenue,
           coalesce(sum(merchandise_net) FILTER (WHERE NOT is_cancelled), 0) AS merch_nc
    FROM mart.fct_orders
),
li AS (
    SELECT coalesce(sum(line_total - cogs_amount) FILTER (WHERE is_kept_line), 0) AS margin,
           coalesce(sum(line_total) FILTER (WHERE is_kept_line), 0) AS kept,
           count(*) FILTER (WHERE is_return_mature) AS ret_eligible,
           count(*) FILTER (WHERE is_return_mature AND has_return_request) AS returned
    FROM mart.fct_order_items
),
s AS (
    SELECT count(*) FILTER (WHERE is_eligible) AS eligible, count(*) FILTER (WHERE is_converted) AS converted,
           count(*) FILTER (WHERE is_eligible AND added_to_cart) AS cart,
           count(*) FILTER (WHERE is_eligible AND added_to_cart AND NOT is_converted) AS abandoned
    FROM mart.fct_sessions
),
sh AS (
    SELECT count(*) FILTER (WHERE is_due) AS due, count(*) FILTER (WHERE is_on_time) AS on_time,
           count(*) FILTER (WHERE is_delivered) AS delivered,
           coalesce(sum(delivery_days) FILTER (WHERE is_delivered), 0) AS days_sum
    FROM mart.fct_shipments
),
rep AS (
    SELECT count(*) FILTER (WHERE is_repeat_90d_eligible) AS eligible,
           count(*) FILTER (WHERE has_repeat_within_90d) AS repeaters
    FROM mart.dim_customer
),
clv2 AS (SELECT sum(eligible_customers) AS eligible, sum(nmv_12m_total) AS total FROM mart.v_kpi_customer_nmv_12m),
ret AS (
    SELECT sum(active_customers) AS active, sum(cohort_size) AS size
    FROM mart.agg_customer_cohorts WHERE months_since_first_order = 1 AND is_fully_observed
),
dfx AS (
    SELECT sum(defect_lines) AS defects, sum(lines) AS lines
    -- The KPI is NULL for sellers below min volume, so the pooled value uses only sellers where it's defined
    FROM mart.seller_risk_rule_tiers
    WHERE snapshot_date = (SELECT snapshot_date FROM p) AND risk_tier <> 'insufficient_data'
),
rows AS (
    SELECT 'gmv' AS kpi_id, o.gmv::numeric AS numerator, NULL::numeric AS denominator, o.gmv::numeric AS value,
           'all order lines of all placed orders' AS population FROM o
    UNION ALL SELECT 'nmv', o.nmv, NULL, o.nmv, 'non-cancelled lines net of completed refunds' FROM o
    UNION ALL SELECT 'net_revenue', o.net_revenue, NULL, o.net_revenue, 'commission on NMV (unrounded)' FROM o
    UNION ALL SELECT 'take_rate', o.net_revenue, o.nmv, CASE WHEN o.nmv <> 0 THEN o.net_revenue / o.nmv END,
                     'net_revenue / nmv' FROM o
    UNION ALL SELECT 'order_count', o.orders, NULL, o.orders, 'placed orders, all statuses' FROM o
    UNION ALL SELECT 'aov', o.merch_nc, o.nc_orders, CASE WHEN o.nc_orders > 0 THEN o.merch_nc / o.nc_orders END,
                     'non-cancelled orders, before refunds' FROM o
    UNION ALL SELECT 'session_conversion_rate', s.converted, s.eligible,
                     CASE WHEN s.eligible > 0 THEN s.converted::numeric / s.eligible END, 'eligible sessions' FROM s
    UNION ALL SELECT 'cart_abandonment_rate', s.abandoned, s.cart,
                     CASE WHEN s.cart > 0 THEN s.abandoned::numeric / s.cart END, 'eligible cart sessions' FROM s
    UNION ALL SELECT 'repeat_purchase_rate_90d', rep.repeaters, rep.eligible,
                     CASE WHEN rep.eligible > 0 THEN rep.repeaters::numeric / rep.eligible END,
                     'customers with first order >= 90 days before snapshot' FROM rep
    UNION ALL SELECT 'cohort_retention_rate', ret.active, ret.size,
                     CASE WHEN ret.size > 0 THEN ret.active::numeric / ret.size END,
                     'month 1, pooled over fully observed cohorts' FROM ret
    UNION ALL SELECT 'customer_nmv_12m', clv2.total, clv2.eligible,
                     CASE WHEN clv2.eligible > 0 THEN clv2.total / clv2.eligible END,
                     'customers with first order >= 12 months before snapshot' FROM clv2
    UNION ALL SELECT 'gross_margin_rate', li.margin, li.kept, CASE WHEN li.kept <> 0 THEN li.margin / li.kept END,
                     'kept lines (non-cancelled, no completed return)' FROM li
    UNION ALL SELECT 'cancellation_rate', o.cancelled, o.orders,
                     CASE WHEN o.orders > 0 THEN o.cancelled::numeric / o.orders END, 'placed orders' FROM o
    UNION ALL SELECT 'return_rate', li.returned, li.ret_eligible,
                     CASE WHEN li.ret_eligible > 0 THEN li.returned::numeric / li.ret_eligible END,
                     'lines delivered >= return_window before snapshot' FROM li
    UNION ALL SELECT 'on_time_delivery_rate', sh.on_time, sh.due,
                     CASE WHEN sh.due > 0 THEN sh.on_time::numeric / sh.due END, 'due shipments' FROM sh
    UNION ALL SELECT 'avg_delivery_days', sh.days_sum, sh.delivered,
                     CASE WHEN sh.delivered > 0 THEN sh.days_sum / sh.delivered END, 'delivered shipments' FROM sh
    UNION ALL SELECT 'seller_defect_rate', dfx.defects, dfx.lines,
                     CASE WHEN dfx.lines > 0 THEN dfx.defects::numeric / dfx.lines END,
                     'pooled over sellers with >= min lines, trailing window at the data-end snapshot' FROM dfx
)
SELECT kpi_id, numerator, denominator, value, population FROM rows;
