-- Funnel KPIs (session_conversion_rate, cart_abandonment_rate). Period: session_start_ts (UTC month).
-- Source grain: fct_sessions. A session with several orders is converted once.
CREATE OR REPLACE VIEW mart.v_kpi_funnel_monthly AS
SELECT
    s.session_month                                                              AS month_start,
    count(*)                                                                     AS sessions,
    count(*) FILTER (WHERE s.is_eligible)                                        AS eligible_sessions,
    count(*) FILTER (WHERE s.is_converted)                                       AS converted_sessions,
    CASE WHEN count(*) FILTER (WHERE s.is_eligible) > 0
         THEN (count(*) FILTER (WHERE s.is_converted))::numeric
              / count(*) FILTER (WHERE s.is_eligible) END                        AS session_conversion_rate,
    count(*) FILTER (WHERE s.is_eligible AND s.added_to_cart)                    AS cart_sessions,
    count(*) FILTER (WHERE s.is_eligible AND s.added_to_cart AND NOT s.is_converted) AS abandoned_cart_sessions,
    CASE WHEN count(*) FILTER (WHERE s.is_eligible AND s.added_to_cart) > 0
         THEN (count(*) FILTER (WHERE s.is_eligible AND s.added_to_cart AND NOT s.is_converted))::numeric
              / count(*) FILTER (WHERE s.is_eligible AND s.added_to_cart) END    AS cart_abandonment_rate,
    sum(s.attributed_order_count)                                                AS attributed_orders
FROM mart.fct_sessions s
GROUP BY s.session_month;

-- Attribution coverage (catalog: unattributed orders are reported as a coverage metric). Order month.
CREATE OR REPLACE VIEW mart.v_attribution_coverage_monthly AS
SELECT o.order_month AS month_start, o.attribution_reason, count(*) AS orders,
       count(*)::numeric / sum(count(*)) OVER (PARTITION BY o.order_month) AS share_of_orders
FROM mart.fct_orders o
GROUP BY o.order_month, o.attribution_reason;
