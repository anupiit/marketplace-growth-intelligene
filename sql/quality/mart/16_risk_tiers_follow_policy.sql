-- Tiers follow the configured thresholds and precedence exactly; high breaches are a subset of medium
SELECT t.seller_id, t.snapshot_date FROM mart.seller_risk_rule_tiers t CROSS JOIN mart.kpi_params p
WHERE t.risk_tier <> CASE
        WHEN t.lines < p.risk_min_lines THEN 'insufficient_data'
        WHEN cardinality(t.breached_high) > 0 THEN 'high'
        WHEN cardinality(t.breached_medium) > 0 THEN 'medium' ELSE 'low' END
   OR NOT (t.breached_high <@ t.breached_medium)
   OR (t.seller_defect_rate IS NOT NULL AND t.seller_defect_rate <> t.defect_lines::numeric / t.lines)
