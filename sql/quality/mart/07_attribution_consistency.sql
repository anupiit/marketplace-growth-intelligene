-- Converted sessions = distinct attributed sessions; order counts add up; bots never convert;
-- every attributed order lies inside its eligible session's window with a matching customer
SELECT 'converted vs distinct attributed sessions' AS issue
WHERE (SELECT count(*) FROM mart.fct_sessions WHERE is_converted)
   <> (SELECT count(DISTINCT attributed_session_id) FROM mart.fct_orders WHERE is_attributed)
UNION ALL SELECT 'attributed order count'
WHERE (SELECT sum(attributed_order_count) FROM mart.fct_sessions) <> (SELECT count(*) FROM mart.fct_orders WHERE is_attributed)
UNION ALL SELECT 'bot converted' FROM mart.fct_sessions WHERE is_bot_traffic AND is_converted
UNION ALL SELECT 'attributed outside window or ineligible'
FROM mart.fct_orders o JOIN mart.fct_sessions s ON s.session_id = o.attributed_session_id CROSS JOIN mart.kpi_params p
WHERE NOT s.is_eligible OR o.order_ts < s.session_start_ts
   OR o.order_ts > coalesce(s.session_end_ts, s.session_start_ts) + p.attribution_window
   OR (p.require_customer_match AND s.customer_id IS NOT NULL AND s.customer_id <> o.customer_id)
UNION ALL SELECT 'resolved customer missing on converted session'
FROM mart.fct_sessions WHERE is_converted AND resolved_customer_id IS NULL
