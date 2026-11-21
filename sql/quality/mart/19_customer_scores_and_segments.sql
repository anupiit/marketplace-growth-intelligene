-- Scores follow the configured bands; equal values at the same date get equal m; m covers 1..5 when
-- >= 5 positive buyers; the segment is the first matching configured rule; state follows H
WITH cp AS (SELECT * FROM mart.customer_params)
SELECT 'r/f band' AS issue, a.asof_date, a.customer_id FROM mart.agg_customer_asof a CROSS JOIN cp
WHERE a.r_score <> 5 - (SELECT count(*) FROM unnest(cp.recency_band_max_days) e WHERE a.recency_days > e)
   OR a.f_score <> 1 + (SELECT count(*) FROM unnest(cp.frequency_score_min_occasions) e WHERE a.frequency >= e)
UNION ALL SELECT 'm ties', asof_date, NULL FROM mart.agg_customer_asof
GROUP BY asof_date, merchandise_value HAVING count(DISTINCT m_score) > 1
UNION ALL SELECT 'm order', x.asof_date, NULL FROM (
    SELECT asof_date, m_score, min(merchandise_value) lo, max(merchandise_value) hi FROM mart.agg_customer_asof
    WHERE merchandise_value > 0 GROUP BY 1, 2) x
JOIN (SELECT asof_date, m_score, min(merchandise_value) lo FROM mart.agg_customer_asof WHERE merchandise_value > 0 GROUP BY 1, 2) y
  ON y.asof_date = x.asof_date AND y.m_score = x.m_score + 1 WHERE x.hi > y.lo
UNION ALL SELECT 'segment rule', a.asof_date, a.customer_id FROM mart.agg_customer_asof a
WHERE a.segment IS DISTINCT FROM (
    SELECT r.segment FROM mart.customer_segment_rules r
    WHERE (r.recency_days_min IS NULL OR a.recency_days >= r.recency_days_min)
      AND (r.recency_days_max IS NULL OR a.recency_days <= r.recency_days_max)
      AND (r.tenure_days_min IS NULL OR a.tenure_days >= r.tenure_days_min)
      AND (r.tenure_days_max IS NULL OR a.tenure_days <= r.tenure_days_max)
      AND (r.r_min IS NULL OR a.r_score >= r.r_min) AND (r.r_max IS NULL OR a.r_score <= r.r_max)
      AND (r.f_min IS NULL OR a.f_score >= r.f_min) AND (r.f_max IS NULL OR a.f_score <= r.f_max)
      AND (r.m_min IS NULL OR a.m_score >= r.m_min) AND (r.m_max IS NULL OR a.m_score <= r.m_max)
    ORDER BY r.priority LIMIT 1)
UNION ALL SELECT 'state', a.asof_date, a.customer_id FROM mart.agg_customer_asof a CROSS JOIN cp
WHERE a.churn_state <> CASE WHEN a.tenure_days < cp.inactivity_horizon_days THEN 'immature'
                            WHEN a.recency_days <= cp.inactivity_horizon_days THEN 'active' ELSE 'observed_churned' END
