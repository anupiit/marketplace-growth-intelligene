-- Monthly activity and profile reconcile to occasions / orders; profile = one row per data-end buyer
SELECT 'new customers' AS issue WHERE (SELECT sum(new_customers) FROM mart.agg_customer_activity_monthly)
    <> (SELECT count(*) FROM mart.fct_purchase_occasions WHERE occasion_seq = 1)
UNION ALL SELECT 'occasions' WHERE (SELECT sum(occasions) FROM mart.agg_customer_activity_monthly) <> (SELECT count(*) FROM mart.fct_purchase_occasions)
UNION ALL SELECT 'nmv split' WHERE (SELECT sum(nmv_new + nmv_returning) FROM mart.agg_customer_activity_monthly) <> (SELECT sum(nmv) FROM mart.fct_purchase_occasions)
UNION ALL SELECT 'profile rows' WHERE (SELECT count(*) FROM mart.agg_customer_profile) <> (SELECT count(DISTINCT customer_id) FROM mart.fct_purchase_occasions)
UNION ALL SELECT 'profile value' WHERE (SELECT sum(nmv_total) FROM mart.agg_customer_profile) <> (SELECT sum(nmv) FROM mart.fct_orders WHERE NOT is_cancelled)
   OR (SELECT sum(net_revenue_total) FROM mart.agg_customer_profile) <> (SELECT sum(net_revenue) FROM mart.fct_orders WHERE NOT is_cancelled)
   OR (SELECT sum(merchandise_total) FROM mart.agg_customer_profile) <> (SELECT sum(merchandise_net) FROM mart.fct_orders WHERE NOT is_cancelled)
UNION ALL SELECT 'profile vs current asof' WHERE (SELECT count(*) FROM mart.agg_customer_profile)
    <> (SELECT count(*) FROM mart.agg_customer_asof a JOIN mart.kpi_params p ON a.asof_date = p.snapshot_date)
UNION ALL SELECT 'segment share sum' WHERE EXISTS (
    SELECT 1 FROM mart.v_customer_segment_summary GROUP BY asof_date HAVING abs(sum(share_of_buyers) - 1) > 1e-12)
UNION ALL SELECT 'value deciles sum' WHERE (SELECT sum(nmv) FROM mart.v_customer_value_contribution) <> (SELECT sum(nmv_total) FROM mart.agg_customer_profile)
