-- =============================================================================================
-- agg_daily_kpis. GRAIN: one row per UTC day inside the observation window
-- [window_start_date, snapshot_date), plus later promise dates that carry due shipments.
--
-- Each KPI component is bucketed by that KPI's own period_date (config/kpi_definitions.yaml):
--   order_ts                -> orders, GMV, NMV, net revenue, AOV, margin, cancellations, returns
--   session_start_ts        -> sessions, conversions, cart abandonment
--   promised_delivery_date  -> due / on-time shipments
--   delivered_ts            -> delivered shipments, delivery-days sum
-- ADDITIVE components (counts and sums) are the source of truth. The *_rate / aov / avg_* columns
-- are daily ratios for convenience. NEVER sum or average them across days: recompute
-- SUM(numerator) / SUM(denominator) instead (sql/quality/mart asserts this reconciles).
-- =============================================================================================
DROP TABLE IF EXISTS mart.agg_daily_kpis CASCADE;
CREATE TABLE mart.agg_daily_kpis (
    date_key                     DATE           NOT NULL,
    -- order date ------------------------------------------------------------------------------
    orders_placed                INTEGER        NOT NULL,
    orders_cancelled             INTEGER        NOT NULL,
    orders_non_cancelled         INTEGER        NOT NULL,
    gmv                          NUMERIC(16,2)  NOT NULL,
    merchandise_non_cancelled    NUMERIC(16,2)  NOT NULL,   -- AOV numerator
    nmv                          NUMERIC(16,2)  NOT NULL,
    net_revenue                  NUMERIC(22,6)  NOT NULL,
    kept_line_total              NUMERIC(16,2)  NOT NULL,   -- margin denominator
    gross_margin_amount          NUMERIC(16,2)  NOT NULL,   -- margin numerator
    return_eligible_lines        INTEGER        NOT NULL,   -- delivered, mature lines (by order date)
    returned_lines               INTEGER        NOT NULL,
    -- session date ----------------------------------------------------------------------------
    eligible_sessions            INTEGER        NOT NULL,
    converted_sessions           INTEGER        NOT NULL,
    cart_sessions                INTEGER        NOT NULL,
    abandoned_cart_sessions      INTEGER        NOT NULL,
    -- promised date ---------------------------------------------------------------------------
    due_shipments                INTEGER        NOT NULL,
    on_time_shipments            INTEGER        NOT NULL,
    -- delivered date --------------------------------------------------------------------------
    delivered_shipments          INTEGER        NOT NULL,
    delivery_days_sum            NUMERIC        NOT NULL,
    -- convenience daily ratios (NULL when the denominator is 0) ----------------------------------
    aov                          NUMERIC         NULL,
    take_rate                    NUMERIC         NULL,
    session_conversion_rate      NUMERIC         NULL,
    cart_abandonment_rate        NUMERIC         NULL,
    cancellation_rate            NUMERIC         NULL,
    gross_margin_rate            NUMERIC         NULL,
    return_rate                  NUMERIC         NULL,
    on_time_delivery_rate        NUMERIC         NULL,
    avg_delivery_days            NUMERIC         NULL,
    CONSTRAINT pk_agg_daily_kpis PRIMARY KEY (date_key),
    CONSTRAINT ck_adk_orders CHECK (orders_placed = orders_cancelled + orders_non_cancelled),
    CONSTRAINT ck_adk_bounds CHECK (converted_sessions <= eligible_sessions AND abandoned_cart_sessions <= cart_sessions
        AND on_time_shipments <= due_shipments AND returned_lines <= return_eligible_lines)
);

INSERT INTO mart.agg_daily_kpis (
    date_key, orders_placed, orders_cancelled, orders_non_cancelled, gmv, merchandise_non_cancelled,
    nmv, net_revenue, kept_line_total, gross_margin_amount, return_eligible_lines, returned_lines,
    eligible_sessions, converted_sessions, cart_sessions, abandoned_cart_sessions, due_shipments,
    on_time_shipments, delivered_shipments, delivery_days_sum, aov, take_rate, session_conversion_rate,
    cart_abandonment_rate, cancellation_rate, gross_margin_rate, return_rate, on_time_delivery_rate,
    avg_delivery_days
)
WITH days AS (
    -- Observation window, plus any later promise date carrying a due shipment (delivered early
    -- against a promise after the snapshot), so on-time components never drop out.
    SELECT date_key FROM mart.dim_date WHERE is_in_observation_window
    UNION
    SELECT DISTINCT promised_delivery_date FROM mart.fct_shipments WHERE is_due
),
o AS (
    SELECT order_date AS d, count(*) AS placed, count(*) FILTER (WHERE is_cancelled) AS cancelled,
           sum(gmv) AS gmv, coalesce(sum(merchandise_net) FILTER (WHERE NOT is_cancelled), 0) AS merch,
           sum(nmv) AS nmv, sum(net_revenue) AS net_revenue
    FROM mart.fct_orders GROUP BY order_date
),
li AS (
    SELECT order_date AS d,
           coalesce(sum(line_total) FILTER (WHERE is_kept_line), 0) AS kept,
           coalesce(sum(line_total - cogs_amount) FILTER (WHERE is_kept_line), 0) AS margin,
           count(*) FILTER (WHERE is_return_mature) AS ret_eligible,
           count(*) FILTER (WHERE is_return_mature AND has_return_request) AS returned
    FROM mart.fct_order_items GROUP BY order_date
),
s AS (   -- single scan of the largest fact
    SELECT session_date AS d, count(*) FILTER (WHERE is_eligible) AS eligible,
           count(*) FILTER (WHERE is_converted) AS converted,
           count(*) FILTER (WHERE is_eligible AND added_to_cart) AS cart,
           count(*) FILTER (WHERE is_eligible AND added_to_cart AND NOT is_converted) AS abandoned
    FROM mart.fct_sessions GROUP BY session_date
),
due AS (
    SELECT promised_delivery_date AS d, count(*) FILTER (WHERE is_due) AS due,
           count(*) FILTER (WHERE is_on_time) AS on_time
    FROM mart.fct_shipments GROUP BY promised_delivery_date
),
dlv AS (
    SELECT delivered_date AS d, count(*) AS delivered, sum(delivery_days) AS days_sum
    FROM mart.fct_shipments WHERE is_delivered GROUP BY delivered_date
),
j AS (
    SELECT days.date_key,
        coalesce(o.placed, 0) AS placed, coalesce(o.cancelled, 0) AS cancelled,
        coalesce(o.gmv, 0) AS gmv, coalesce(o.merch, 0) AS merch, coalesce(o.nmv, 0) AS nmv,
        coalesce(o.net_revenue, 0) AS net_revenue, coalesce(li.kept, 0) AS kept,
        coalesce(li.margin, 0) AS margin, coalesce(li.ret_eligible, 0) AS ret_eligible,
        coalesce(li.returned, 0) AS returned, coalesce(s.eligible, 0) AS eligible,
        coalesce(s.converted, 0) AS converted, coalesce(s.cart, 0) AS cart,
        coalesce(s.abandoned, 0) AS abandoned, coalesce(due.due, 0) AS due,
        coalesce(due.on_time, 0) AS on_time, coalesce(dlv.delivered, 0) AS delivered,
        coalesce(dlv.days_sum, 0) AS days_sum
    FROM days
    LEFT JOIN o ON o.d = days.date_key
    LEFT JOIN li ON li.d = days.date_key
    LEFT JOIN s ON s.d = days.date_key
    LEFT JOIN due ON due.d = days.date_key
    LEFT JOIN dlv ON dlv.d = days.date_key
)
SELECT date_key, placed, cancelled, placed - cancelled, gmv, merch, nmv, net_revenue, kept, margin,
       ret_eligible, returned, eligible, converted, cart, abandoned, due, on_time, delivered, days_sum,
       CASE WHEN placed - cancelled > 0 THEN merch / (placed - cancelled) END,
       CASE WHEN nmv <> 0 THEN net_revenue / nmv END,
       CASE WHEN eligible > 0 THEN converted::numeric / eligible END,
       CASE WHEN cart > 0 THEN abandoned::numeric / cart END,
       CASE WHEN placed > 0 THEN cancelled::numeric / placed END,
       CASE WHEN kept > 0 THEN margin / kept END,
       CASE WHEN ret_eligible > 0 THEN returned::numeric / ret_eligible END,
       CASE WHEN due > 0 THEN on_time::numeric / due END,
       CASE WHEN delivered > 0 THEN days_sum / delivered END
FROM j;

-- Foreign keys added after the bulk insert: validated in one set-based pass
ALTER TABLE mart.agg_daily_kpis
    ADD CONSTRAINT fk_adk_date FOREIGN KEY (date_key) REFERENCES mart.dim_date (date_key);
