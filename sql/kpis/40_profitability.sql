-- gross_margin_rate. Period: order_ts (UTC month). Grain source: fct_order_items, kept lines only
-- (non-cancelled orders, no completed return).
CREATE OR REPLACE VIEW mart.v_kpi_gross_margin_monthly AS
SELECT i.order_month AS month_start,
       (i.order_month + interval '1 month') <= (SELECT snapshot_ts - return_window FROM mart.kpi_params)
           AS is_refund_mature,
       coalesce(sum(i.line_total - i.cogs_amount) FILTER (WHERE i.is_kept_line), 0) AS gross_margin_amount,
       coalesce(sum(i.line_total) FILTER (WHERE i.is_kept_line), 0)                 AS kept_line_total,
       CASE WHEN coalesce(sum(i.line_total) FILTER (WHERE i.is_kept_line), 0) <> 0
            THEN sum(i.line_total - i.cogs_amount) FILTER (WHERE i.is_kept_line)
                 / sum(i.line_total) FILTER (WHERE i.is_kept_line) END              AS gross_margin_rate
FROM mart.fct_order_items i
GROUP BY i.order_month;
