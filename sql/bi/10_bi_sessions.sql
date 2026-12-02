-- =============================================================================================
-- Power BI presentation view (Phase 6). Aggregation of mart.fct_sessions ONLY; no new definitions.
-- GRAIN: session_date x channel x device_type x landing_page_type x is_anonymous x is_bot_traffic.
-- Counts use the approved funnel definitions of sql/kpis/20_funnel.sql exactly:
--   eligible  = fct_sessions.is_eligible (bot traffic excluded per the attribution rules)
--   cart      = eligible AND added_to_cart
--   converted = fct_sessions.is_converted (eligible session with >= 1 attributed order)
--   abandoned = cart AND NOT converted
-- Sessions carry no product or category, so traffic cannot be split by category.
-- Conversion is a lower bound for anonymous browsing that is only linked at checkout.
-- =============================================================================================
DROP VIEW IF EXISTS mart.bi_sessions_daily CASCADE;
CREATE VIEW mart.bi_sessions_daily AS
SELECT
    s.session_date,
    s.channel,
    s.device_type,
    s.landing_page_type,
    s.is_anonymous,
    s.is_bot_traffic,
    count(*)                                                                          AS sessions,
    count(*) FILTER (WHERE s.is_eligible)                                             AS eligible_sessions,
    count(*) FILTER (WHERE s.is_eligible AND s.added_to_cart)                         AS cart_sessions,
    count(*) FILTER (WHERE s.is_converted)                                            AS converted_sessions,
    count(*) FILTER (WHERE s.is_eligible AND s.added_to_cart AND NOT s.is_converted)  AS abandoned_cart_sessions,
    count(*) FILTER (WHERE s.is_bounce)                                               AS bounce_sessions,
    sum(s.pages_viewed)::bigint                                                       AS pages_viewed,
    sum(s.attributed_order_count)::bigint                                             AS attributed_orders
FROM mart.fct_sessions s
GROUP BY s.session_date, s.channel, s.device_type, s.landing_page_type, s.is_anonymous, s.is_bot_traffic;
