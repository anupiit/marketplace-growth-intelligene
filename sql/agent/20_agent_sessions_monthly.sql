-- =============================================================================================
-- Phase 7C: monthly session funnel for the AI analyst, ONE dimension at a time.
-- Replaces the agent's access to mart.bi_sessions_daily (Phase 7B review: about one in six of its
-- day x channel x device x landing page x visitor cells held a single session). bi_sessions_daily and
-- Power BI are unchanged; mart.fct_sessions stays denied to mgip_agent.
--
-- GRAIN: month_start x dimension x dimension_value, dimension in
--   channel | device_type | landing_page_type | visitor_type ('anonymous' / 'identified').
-- Dimensions are never crossed with each other, so no joint small cells exist.
--
-- Definitions are the approved ones, read from mart.fct_sessions exactly as v_kpi_funnel_monthly does:
-- eligible = is_eligible (bots excluded), converted = is_converted, cart = eligible AND added_to_cart,
-- abandoned = cart AND NOT converted, bucketed by session_month (session_start_ts, UTC).
-- Within each (month, dimension) the values sum to the month's v_kpi_funnel_monthly totals
-- (assertion 27), unless the group is suppressed.
--
-- Small-cell protection: if ANY value of a (month, dimension) group has fewer than 10 sessions,
-- every count of the WHOLE group is NULL and is_suppressed = TRUE. Suppressing the whole group
-- (not just the small cell) stops the cell from being recovered by subtracting the other values
-- from the monthly total. On FULL no group is suppressed (smallest cell 1,591 sessions).
-- No session id, customer id, timestamp or individual session attribute is exposed.
-- =============================================================================================
DROP VIEW IF EXISTS mart.agent_sessions_monthly CASCADE;
CREATE VIEW mart.agent_sessions_monthly AS
WITH g AS (
    SELECT
        s.session_month,
        CASE
            WHEN GROUPING(s.channel) = 0 THEN 'channel'
            WHEN GROUPING(s.device_type) = 0 THEN 'device_type'
            WHEN GROUPING(s.landing_page_type) = 0 THEN 'landing_page_type'
            ELSE 'visitor_type'
        END                                                                    AS dimension,
        CASE
            WHEN GROUPING(s.channel) = 0 THEN s.channel
            WHEN GROUPING(s.device_type) = 0 THEN s.device_type
            WHEN GROUPING(s.landing_page_type) = 0 THEN s.landing_page_type
            WHEN s.is_anonymous THEN 'anonymous'
            ELSE 'identified'
        END                                                                    AS dimension_value,
        count(*)                                                               AS sessions,
        count(*) FILTER (WHERE s.is_eligible)                                  AS eligible_sessions,
        count(*) FILTER (WHERE s.is_converted)                                 AS converted_sessions,
        count(*) FILTER (WHERE s.is_eligible AND s.added_to_cart)              AS cart_sessions,
        count(*) FILTER (WHERE s.is_eligible AND s.added_to_cart AND NOT s.is_converted)
                                                                               AS abandoned_cart_sessions,
        sum(s.attributed_order_count)                                          AS attributed_orders
    FROM mart.fct_sessions s
    GROUP BY GROUPING SETS (
        (s.session_month, s.channel),
        (s.session_month, s.device_type),
        (s.session_month, s.landing_page_type),
        (s.session_month, s.is_anonymous)
    )
),
flagged AS (
    SELECT g.*, min(g.sessions) OVER (PARTITION BY g.session_month, g.dimension) < 10 AS is_suppressed
    FROM g
)
SELECT
    session_month                                                       AS month_start,
    dimension,
    dimension_value,
    CASE WHEN NOT is_suppressed THEN sessions END                       AS sessions,
    CASE WHEN NOT is_suppressed THEN eligible_sessions END              AS eligible_sessions,
    CASE WHEN NOT is_suppressed THEN converted_sessions END             AS converted_sessions,
    CASE WHEN NOT is_suppressed THEN cart_sessions END                  AS cart_sessions,
    CASE WHEN NOT is_suppressed THEN abandoned_cart_sessions END        AS abandoned_cart_sessions,
    CASE WHEN NOT is_suppressed THEN attributed_orders END              AS attributed_orders,
    is_suppressed
FROM flagged;

COMMENT ON VIEW mart.agent_sessions_monthly IS
    'Phase 7C: monthly session funnel by one dimension at a time for the AI analyst; groups with a cell under 10 sessions are suppressed (synthetic data).';
