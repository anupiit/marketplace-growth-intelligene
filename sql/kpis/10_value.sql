-- Value KPIs (gmv, nmv, net_revenue, take_rate, order_count, aov). Period: order_ts (UTC month).
-- Source grain: fct_orders (one row per order). Its money columns are rolled up from lines, so
-- nothing here joins to lines: no fanout. NMV / net revenue of months that end inside the return window
-- can still fall as refunds arrive (catalog edge case): is_refund_mature flags this, the value isn't hidden.
CREATE OR REPLACE VIEW mart.v_kpi_value_monthly AS
SELECT
    o.order_month                                                   AS month_start,
    (o.order_month + interval '1 month') <= (SELECT snapshot_ts - return_window FROM mart.kpi_params) AS is_refund_mature,
    count(*)                                                        AS order_count,
    count(*) FILTER (WHERE NOT o.is_cancelled)                      AS non_cancelled_orders,
    sum(o.gmv)                                                      AS gmv,
    sum(o.nmv)                                                      AS nmv,
    sum(o.net_revenue)                                              AS net_revenue,
    CASE WHEN sum(o.nmv) <> 0 THEN sum(o.net_revenue) / sum(o.nmv) END            AS take_rate,
    coalesce(sum(o.merchandise_net) FILTER (WHERE NOT o.is_cancelled), 0)         AS aov_numerator,
    CASE WHEN count(*) FILTER (WHERE NOT o.is_cancelled) > 0
         THEN sum(o.merchandise_net) FILTER (WHERE NOT o.is_cancelled)
              / count(*) FILTER (WHERE NOT o.is_cancelled) END                    AS aov
FROM mart.fct_orders o
GROUP BY o.order_month;
