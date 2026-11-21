-- Maturity: immature lines never in the return denominator; ineligible customers keep NULL outcomes;
-- immature or low-volume seller months have NULL defect rate; risk tiers respect min lines and windows
SELECT 'immature return line counted' AS issue FROM mart.fct_order_items i CROSS JOIN mart.kpi_params p
WHERE i.is_return_mature AND (i.delivered_ts IS NULL OR i.delivered_ts > p.snapshot_ts - p.return_window)
UNION ALL SELECT 'repeat outcome on ineligible customer' FROM mart.dim_customer
WHERE NOT is_repeat_90d_eligible AND has_repeat_within_90d IS NOT NULL
UNION ALL SELECT 'repeat eligibility wrong' FROM mart.dim_customer d CROSS JOIN mart.kpi_params p
WHERE d.is_repeat_90d_eligible <> coalesce(d.first_order_ts <= p.snapshot_ts - interval '90 days', false)
UNION ALL SELECT 'nmv_12m eligibility wrong' FROM mart.dim_customer d CROSS JOIN mart.kpi_params p
WHERE d.is_nmv_12m_eligible <> coalesce(d.first_order_ts <= p.snapshot_ts - interval '12 months', false)
UNION ALL SELECT 'immature seller month has defect rate' FROM mart.agg_seller_monthly
WHERE NOT is_defect_mature AND seller_defect_rate IS NOT NULL
UNION ALL SELECT 'low-volume seller month has defect rate' FROM mart.agg_seller_monthly m CROSS JOIN mart.kpi_params p
WHERE m.lines < p.min_seller_lines_for_rate AND m.seller_defect_rate IS NOT NULL
UNION ALL SELECT 'risk tier ignores min lines' FROM mart.seller_risk_rule_tiers t CROSS JOIN mart.kpi_params p
WHERE (t.lines < p.risk_min_lines) <> (t.risk_tier = 'insufficient_data')
UNION ALL SELECT 'risk window not mature' FROM mart.seller_risk_rule_tiers t CROSS JOIN mart.kpi_params p
WHERE t.window_end > (t.snapshot_date - p.return_window)::date
