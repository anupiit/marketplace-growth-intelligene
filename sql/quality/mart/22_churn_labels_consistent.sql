-- Labels: NULL while immature or not applicable; maturity follows T + H <= snapshot; outcome agrees
-- with next_occasion_ts; one label row per as-of row
WITH p AS (SELECT * FROM mart.kpi_params), cp AS (SELECT * FROM mart.customer_params)
SELECT 'rows' AS issue, NULL::date FROM (SELECT 1) x
WHERE (SELECT count(*) FROM mart.customer_churn_labels) <> (SELECT count(*) FROM mart.agg_customer_asof)
UNION ALL SELECT 'maturity', l.asof_date FROM mart.customer_churn_labels l, p, cp
WHERE l.is_label_mature <> ((l.asof_date::timestamp AT TIME ZONE 'UTC') + make_interval(days => cp.inactivity_horizon_days) <= p.snapshot_ts)
UNION ALL SELECT 'outcome', l.asof_date FROM mart.customer_churn_labels l
WHERE (l.churned_within_h IS NOT NULL AND l.churned_within_h <> (l.next_occasion_ts IS NULL))
   OR (l.reactivated_within_h IS NOT NULL AND l.reactivated_within_h <> (l.next_occasion_ts IS NOT NULL))
UNION ALL SELECT 'state copy', l.asof_date FROM mart.customer_churn_labels l
JOIN mart.agg_customer_asof a USING (asof_date, customer_id) WHERE a.churn_state <> l.churn_state
