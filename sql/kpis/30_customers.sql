-- Customer KPIs. Period: dim_customer.first_order_ts (cohort month).
-- Right-censoring is handled by the eligibility flags in dim_customer and by NULL cells in
-- agg_customer_cohorts. Ineligible customers are excluded, never counted as non-repeaters.

-- repeat_purchase_rate_90d by cohort month
CREATE OR REPLACE VIEW mart.v_kpi_repeat_purchase_90d AS
SELECT d.cohort_month,
       count(*) FILTER (WHERE d.is_repeat_90d_eligible)                              AS eligible_customers,
       count(*) FILTER (WHERE d.has_repeat_within_90d)                               AS repeat_customers,
       CASE WHEN count(*) FILTER (WHERE d.is_repeat_90d_eligible) > 0
            THEN (count(*) FILTER (WHERE d.has_repeat_within_90d))::numeric
                 / count(*) FILTER (WHERE d.is_repeat_90d_eligible) END              AS repeat_purchase_rate_90d
FROM mart.dim_customer d
WHERE d.is_purchaser
GROUP BY d.cohort_month;

-- cohort_retention_rate (cohort_month x months_since_first_order). Immature cells are NULL.
CREATE OR REPLACE VIEW mart.v_kpi_cohort_retention AS
SELECT cohort_month, months_since_first_order, activity_month, cohort_size, is_fully_observed,
       active_customers, retention_rate AS cohort_retention_rate
FROM mart.agg_customer_cohorts;

-- customer_nmv_12m by cohort month: NMV of orders placed < first_order_ts + 12 months, eligible
-- customers only. Refunds are already netted on the order (order-date assignment).
CREATE OR REPLACE VIEW mart.v_kpi_customer_nmv_12m AS
WITH per_customer AS (
    SELECT d.customer_id, d.cohort_month,
           coalesce(sum(o.nmv) FILTER (WHERE o.order_ts < d.first_order_ts + interval '12 months'), 0) AS nmv_12m
    FROM mart.dim_customer d
    LEFT JOIN mart.fct_orders o ON o.customer_id = d.customer_id
    WHERE d.is_nmv_12m_eligible
    GROUP BY d.customer_id, d.cohort_month
)
SELECT cohort_month, count(*) AS eligible_customers, sum(nmv_12m) AS nmv_12m_total,
       sum(nmv_12m) / count(*) AS customer_nmv_12m
FROM per_customer
GROUP BY cohort_month;
