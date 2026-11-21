-- One interval row per occasion; exactly one censored (last) row per customer; next = following occasion
SELECT 'rows' AS issue, NULL::bigint AS id WHERE (SELECT count(*) FROM mart.fct_purchase_intervals) <> (SELECT count(*) FROM mart.fct_purchase_occasions)
UNION ALL SELECT 'censored per customer', customer_id FROM mart.fct_purchase_intervals
GROUP BY customer_id HAVING count(*) FILTER (WHERE is_censored) <> 1
UNION ALL SELECT 'next occasion', i.occasion_id FROM mart.fct_purchase_intervals i
LEFT JOIN mart.fct_purchase_occasions n ON n.customer_id = i.customer_id AND n.occasion_seq = i.occasion_seq + 1
WHERE i.next_occasion_ts IS DISTINCT FROM n.occasion_ts
UNION ALL SELECT 'censored not last', i.occasion_id FROM mart.fct_purchase_intervals i
WHERE i.is_censored AND i.occasion_seq <> (SELECT max(occasion_seq) FROM mart.fct_purchase_occasions o WHERE o.customer_id = i.customer_id)
