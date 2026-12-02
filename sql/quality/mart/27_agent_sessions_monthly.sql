-- Phase 7C agent_sessions_monthly (offending checks):
--  * exactly the four approved dimensions; one row per (month, dimension, value)
--  * no unsuppressed cell below 10 sessions; suppression covers the whole (month, dimension) group
--    and a suppressed row carries no counts
--  * every unsuppressed (month, dimension) group sums exactly to the approved monthly funnel
--    (v_kpi_funnel_monthly: sessions, eligible, converted, cart, abandoned, attributed orders)
--  * every funnel month appears for every dimension
WITH a AS (SELECT * FROM mart.agent_sessions_monthly),
grp AS (
    SELECT month_start, dimension, bool_and(is_suppressed) all_s, bool_or(is_suppressed) any_s,
           sum(sessions) n, sum(eligible_sessions) e, sum(converted_sessions) c, sum(cart_sessions) k,
           sum(abandoned_cart_sessions) ab, sum(attributed_orders) ao
    FROM a GROUP BY month_start, dimension
)
SELECT 'unknown_dimension' AS check_name FROM a
    WHERE dimension NOT IN ('channel', 'device_type', 'landing_page_type', 'visitor_type')
UNION ALL SELECT 'duplicate_cell' FROM a GROUP BY month_start, dimension, dimension_value HAVING count(*) > 1
UNION ALL SELECT 'null_value' FROM a WHERE dimension_value IS NULL
UNION ALL SELECT 'small_cell_exposed' FROM a WHERE NOT is_suppressed AND sessions < 10
UNION ALL SELECT 'partial_suppression' FROM grp WHERE any_s AND NOT all_s
UNION ALL SELECT 'suppressed_row_has_counts' FROM a
    WHERE is_suppressed AND num_nonnulls(sessions, eligible_sessions, converted_sessions, cart_sessions,
                                         abandoned_cart_sessions, attributed_orders) > 0
UNION ALL SELECT 'funnel_mismatch' FROM grp g JOIN mart.v_kpi_funnel_monthly f USING (month_start)
    WHERE NOT g.all_s
      AND (g.n, g.e, g.c, g.k, g.ab, g.ao) IS DISTINCT FROM
          (f.sessions, f.eligible_sessions, f.converted_sessions, f.cart_sessions,
           f.abandoned_cart_sessions, f.attributed_orders)
UNION ALL SELECT 'missing_month_dimension' FROM mart.v_kpi_funnel_monthly f
    CROSS JOIN (VALUES ('channel'), ('device_type'), ('landing_page_type'), ('visitor_type')) d(dimension)
    WHERE NOT EXISTS (SELECT 1 FROM grp WHERE grp.month_start = f.month_start AND grp.dimension = d.dimension);
