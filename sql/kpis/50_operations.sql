-- Operations KPIs. Each one is computed on its own fact at its own grain and period date.

-- cancellation_rate. Period: order month. Grain: order.
CREATE OR REPLACE VIEW mart.v_kpi_cancellation_monthly AS
SELECT o.order_month AS month_start, count(*) AS placed_orders,
       count(*) FILTER (WHERE o.is_cancelled) AS cancelled_orders,
       (count(*) FILTER (WHERE o.is_cancelled))::numeric / count(*) AS cancellation_rate,
       count(*) FILTER (WHERE o.is_seller_fault_cancellation) AS seller_fault_cancelled_orders,
       count(*) FILTER (WHERE o.fault_cancellation_attribution = 'single_seller') AS attributed_fault_cancelled_orders,
       count(*) FILTER (WHERE o.fault_cancellation_attribution = 'unattributed_multi_seller')
           AS unattributed_fault_cancelled_orders
FROM mart.fct_orders o
GROUP BY o.order_month;

-- return_rate. Period: order month. Grain: order line. Denominator: lines delivered at least
-- return_window before the snapshot (maturity filter).
CREATE OR REPLACE VIEW mart.v_kpi_return_rate_monthly AS
SELECT i.order_month AS month_start,
       count(*) FILTER (WHERE i.is_return_mature)                          AS return_eligible_lines,
       count(*) FILTER (WHERE i.is_return_mature AND i.has_return_request) AS returned_lines,
       CASE WHEN count(*) FILTER (WHERE i.is_return_mature) > 0
            THEN (count(*) FILTER (WHERE i.is_return_mature AND i.has_return_request))::numeric
                 / count(*) FILTER (WHERE i.is_return_mature) END          AS return_rate
FROM mart.fct_order_items i
GROUP BY i.order_month;

-- on_time_delivery_rate. Period: promised_delivery_date month. Grain: shipment.
CREATE OR REPLACE VIEW mart.v_kpi_on_time_delivery_monthly AS
SELECT s.promised_month AS month_start,
       count(*) FILTER (WHERE s.is_due) AS due_shipments,
       count(*) FILTER (WHERE s.is_on_time) AS on_time_shipments,
       count(*) FILTER (WHERE s.is_due AND NOT s.is_delivered) AS overdue_undelivered_shipments,
       CASE WHEN count(*) FILTER (WHERE s.is_due) > 0
            THEN (count(*) FILTER (WHERE s.is_on_time))::numeric / count(*) FILTER (WHERE s.is_due) END
            AS on_time_delivery_rate
FROM mart.fct_shipments s
GROUP BY s.promised_month;

-- avg_delivery_days. Period: delivered month. Grain: delivered shipment. Median and p90 sit alongside.
CREATE OR REPLACE VIEW mart.v_kpi_delivery_days_monthly AS
SELECT s.delivered_month AS month_start, count(*) AS delivered_shipments,
       sum(s.delivery_days) AS delivery_days_sum,
       avg(s.delivery_days) AS avg_delivery_days,
       percentile_cont(0.5) WITHIN GROUP (ORDER BY s.delivery_days) AS median_delivery_days,
       percentile_cont(0.9) WITHIN GROUP (ORDER BY s.delivery_days) AS p90_delivery_days
FROM mart.fct_shipments s
WHERE s.is_delivered
GROUP BY s.delivered_month;

-- seller_defect_rate. Grain: seller x trailing 90-day window (point-in-time, mature), with tiers.
CREATE OR REPLACE VIEW mart.v_kpi_seller_defect_rate AS
SELECT seller_id, snapshot_date, window_start, window_end, lines, defect_lines, seller_defect_rate,
       risk_tier
FROM mart.seller_risk_rule_tiers;
