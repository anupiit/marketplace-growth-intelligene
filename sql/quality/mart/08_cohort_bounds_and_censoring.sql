-- Month 0 = 1.0; cohort sizes add up to purchasers; immature cells NULL; mature cells present and
-- equal to a recomputation from orders
SELECT 'month0 not 1' AS issue, cohort_month FROM mart.agg_customer_cohorts
WHERE months_since_first_order = 0 AND is_fully_observed AND retention_rate <> 1
UNION ALL SELECT 'cohort sizes', NULL
WHERE (SELECT sum(cohort_size) FROM mart.agg_customer_cohorts WHERE months_since_first_order = 0)
   <> (SELECT count(*) FROM mart.dim_customer WHERE is_purchaser)
UNION ALL SELECT 'immature cell has value', c.cohort_month FROM mart.agg_customer_cohorts c CROSS JOIN mart.kpi_params p
WHERE (c.activity_month + interval '1 month' > p.snapshot_ts) AND (c.is_fully_observed OR c.retention_rate IS NOT NULL)
UNION ALL SELECT 'mature cell flagged immature', c.cohort_month FROM mart.agg_customer_cohorts c CROSS JOIN mart.kpi_params p
WHERE (c.activity_month + interval '1 month' <= p.snapshot_ts) AND NOT c.is_fully_observed
UNION ALL SELECT 'active mismatch', c.cohort_month FROM mart.agg_customer_cohorts c
LEFT JOIN (SELECT d.cohort_month, o.order_month, count(DISTINCT o.customer_id) AS n
           FROM mart.fct_orders o JOIN mart.dim_customer d ON d.customer_id = o.customer_id
           WHERE NOT o.is_cancelled GROUP BY d.cohort_month, o.order_month) a
  ON a.cohort_month = c.cohort_month AND a.order_month = c.activity_month
WHERE c.is_fully_observed AND c.active_customers <> coalesce(a.n, 0)
