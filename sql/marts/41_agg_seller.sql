-- =============================================================================================
-- agg_seller_monthly. GRAIN: seller x calendar month (from the later of onboarding and window start,
-- through the last month before the snapshot). Every rate is stored with its numerator and
-- denominator, so rollups recompute ratios instead of averaging them. Derived rates are
-- unconstrained NUMERIC (exact, unrounded), so a threshold comparison on the stored value is exact.
--
-- Period dates per measure (as in the KPI catalog):
--   lines, money, margin, cancellations, defects, returns  -> order month of the line
--   due / on-time shipments                                -> promised_delivery_date month
--   verified reviews / rating                              -> review month
-- seller_defect_rate here is a monthly scorecard value AS OF THE DATA END (not point-in-time; use
-- seller_risk_rule_tiers for historical snapshots). It is NULL below min_seller_lines_for_rate or
-- while the month is inside the return window (defect components (c) and (d) immature).
-- Out-of-stock cancellations on multi-seller orders are reported as unattributed and are not defects.
-- =============================================================================================
DROP TABLE IF EXISTS mart.agg_seller_monthly CASCADE;
CREATE TABLE mart.agg_seller_monthly (
    seller_id                        BIGINT          NOT NULL,
    month_start                      DATE            NOT NULL,
    lines                            INTEGER         NOT NULL,
    orders                           INTEGER         NOT NULL,
    units                            INTEGER         NOT NULL,
    gmv                              NUMERIC(16,2)   NOT NULL,
    nmv                              NUMERIC(16,2)   NOT NULL,
    net_revenue                      NUMERIC(22,6)   NOT NULL,
    kept_line_total                  NUMERIC(16,2)   NOT NULL,   -- gross margin denominator
    gross_margin_amount              NUMERIC(16,2)   NOT NULL,   -- gross margin numerator
    gross_margin_rate                NUMERIC         NULL,
    cancelled_orders                 INTEGER         NOT NULL,
    order_cancellation_rate          NUMERIC         NULL,
    seller_fault_cancel_lines        INTEGER         NOT NULL,   -- attributed (single-seller orders)
    unattributed_fault_cancel_lines  INTEGER         NOT NULL,   -- multi-seller OOS: not a seller defect
    late_handling_lines              INTEGER         NOT NULL,
    seller_fault_return_lines        INTEGER         NOT NULL,
    negative_review_lines            INTEGER         NOT NULL,
    defect_lines                     INTEGER         NOT NULL,
    is_defect_mature                 BOOLEAN         NOT NULL,
    seller_defect_rate               NUMERIC         NULL,
    return_eligible_lines            INTEGER         NOT NULL,   -- delivered and mature
    returned_lines                   INTEGER         NOT NULL,
    return_rate                      NUMERIC         NULL,
    due_shipments                    INTEGER         NOT NULL,
    on_time_shipments                INTEGER         NOT NULL,
    on_time_delivery_rate            NUMERIC         NULL,
    verified_reviews                 INTEGER         NOT NULL,
    verified_rating_sum              INTEGER         NOT NULL,
    avg_verified_rating              NUMERIC         NULL,
    CONSTRAINT pk_agg_seller_monthly PRIMARY KEY (seller_id, month_start),
    CONSTRAINT ck_asm_numerators CHECK (defect_lines <= lines AND returned_lines <= return_eligible_lines
        AND on_time_shipments <= due_shipments AND cancelled_orders <= orders AND orders <= lines
        AND seller_fault_cancel_lines + unattributed_fault_cancel_lines <= lines),
    CONSTRAINT ck_asm_defect_null CHECK (seller_defect_rate IS NULL OR (is_defect_mature AND lines > 0))
);

INSERT INTO mart.agg_seller_monthly (
    seller_id, month_start, lines, orders, units, gmv, nmv, net_revenue, kept_line_total,
    gross_margin_amount, gross_margin_rate, cancelled_orders, order_cancellation_rate,
    seller_fault_cancel_lines, unattributed_fault_cancel_lines, late_handling_lines,
    seller_fault_return_lines, negative_review_lines, defect_lines, is_defect_mature, seller_defect_rate,
    return_eligible_lines, returned_lines, return_rate, due_shipments, on_time_shipments,
    on_time_delivery_rate, verified_reviews, verified_rating_sum, avg_verified_rating
)
WITH p AS (SELECT * FROM mart.kpi_params),
months AS (
    SELECT s.seller_id, m::date AS month_start
    FROM mart.dim_seller s CROSS JOIN p
    CROSS JOIN LATERAL generate_series(
        greatest(date_trunc('month', s.onboarded_date), date_trunc('month', p.window_start_date)),
        date_trunc('month', p.snapshot_date - 1), interval '1 month') AS m
),
li AS (
    SELECT seller_id, order_month AS month_start, count(*) AS lines, count(DISTINCT order_id) AS orders,
           sum(quantity) AS units, sum(gross_value) AS gmv, sum(nmv_amount) AS nmv,
           sum(net_revenue_amount) AS net_revenue,
           coalesce(sum(line_total) FILTER (WHERE is_kept_line), 0) AS kept,
           coalesce(sum(line_total - cogs_amount) FILTER (WHERE is_kept_line), 0) AS margin,
           count(DISTINCT order_id) FILTER (WHERE is_cancelled_order) AS cancelled_orders,
           count(*) FILTER (WHERE is_seller_fault_cancellation) AS f_cancel,
           count(*) FILTER (WHERE is_unattributed_fault_cancellation) AS f_cancel_unattr,
           count(*) FILTER (WHERE is_late_handling) AS f_late,
           count(*) FILTER (WHERE is_seller_fault_return) AS f_return,
           count(*) FILTER (WHERE has_negative_verified_review) AS f_review,
           count(*) FILTER (WHERE is_defect) AS defects,
           count(*) FILTER (WHERE is_return_mature) AS ret_eligible,
           count(*) FILTER (WHERE is_return_mature AND has_return_request) AS returned
    FROM mart.fct_order_items GROUP BY seller_id, order_month
),
sh AS (
    SELECT seller_id, promised_month AS month_start, count(*) FILTER (WHERE is_due) AS due,
           count(*) FILTER (WHERE is_on_time) AS on_time
    FROM mart.fct_shipments GROUP BY seller_id, promised_month
),
rv AS (
    SELECT seller_id, review_month AS month_start, count(*) AS n, sum(rating) AS rating_sum
    FROM mart.fct_reviews WHERE verified_purchase GROUP BY seller_id, review_month
),
j AS (
    SELECT m.seller_id, m.month_start,
           coalesce(li.lines, 0) AS lines, coalesce(li.orders, 0) AS orders, coalesce(li.units, 0) AS units,
           coalesce(li.gmv, 0) AS gmv, coalesce(li.nmv, 0) AS nmv, coalesce(li.net_revenue, 0) AS net_revenue,
           coalesce(li.kept, 0) AS kept, coalesce(li.margin, 0) AS margin,
           coalesce(li.cancelled_orders, 0) AS cancelled_orders, coalesce(li.f_cancel, 0) AS f_cancel,
           coalesce(li.f_cancel_unattr, 0) AS f_cancel_unattr,
           coalesce(li.f_late, 0) AS f_late, coalesce(li.f_return, 0) AS f_return,
           coalesce(li.f_review, 0) AS f_review, coalesce(li.defects, 0) AS defects,
           coalesce(li.ret_eligible, 0) AS ret_eligible, coalesce(li.returned, 0) AS returned,
           coalesce(sh.due, 0) AS due, coalesce(sh.on_time, 0) AS on_time,
           coalesce(rv.n, 0) AS reviews, coalesce(rv.rating_sum, 0) AS rating_sum,
           (m.month_start + interval '1 month') <= p.snapshot_ts - p.return_window AS mature,
           p.min_seller_lines_for_rate AS min_lines
    FROM months m CROSS JOIN p
    LEFT JOIN li ON li.seller_id = m.seller_id AND li.month_start = m.month_start
    LEFT JOIN sh ON sh.seller_id = m.seller_id AND sh.month_start = m.month_start
    LEFT JOIN rv ON rv.seller_id = m.seller_id AND rv.month_start = m.month_start
)
SELECT seller_id, month_start, lines, orders, units, gmv, nmv, net_revenue, kept, margin,
       CASE WHEN kept > 0 THEN margin / kept END,
       cancelled_orders, CASE WHEN orders > 0 THEN cancelled_orders::numeric / orders END,
       f_cancel, f_cancel_unattr, f_late, f_return, f_review, defects, mature,
       CASE WHEN mature AND lines >= min_lines THEN defects::numeric / lines END,
       ret_eligible, returned, CASE WHEN ret_eligible > 0 THEN returned::numeric / ret_eligible END,
       due, on_time, CASE WHEN due > 0 THEN on_time::numeric / due END,
       reviews, rating_sum, CASE WHEN reviews > 0 THEN rating_sum::numeric / reviews END
FROM j;

-- Foreign keys added after the bulk insert: validated in one set-based pass
ALTER TABLE mart.agg_seller_monthly
    ADD CONSTRAINT fk_asm_seller FOREIGN KEY (seller_id) REFERENCES mart.dim_seller (seller_id),
    ADD CONSTRAINT fk_asm_month FOREIGN KEY (month_start) REFERENCES mart.dim_date (date_key);

-- =============================================================================================
-- seller_risk_rule_tiers. GRAIN: seller x snapshot_date (monthly snapshots).
-- RULE-BASED policy (config/seller_risk_rules.yaml). This is not a model; ML predictions belong
-- in Phase 5.
--
-- Evaluation window per KPI catalog seller_defect_rate: lines ordered in
--   [snapshot - return_window - risk_window, snapshot - return_window)
-- so components (c) and (d) are mature. STRICTLY POINT-IN-TIME: every component uses only events
-- observable before snapshot_date (the AS-OF block below). Since Phase 5B a return's rejection
-- is dated (core.returns.rejected_ts, lifecycle_version 2), so (c) excludes a request only once
-- its rejection had happened. Legacy rows (lifecycle_version 1) keep the Phase 4 treatment:
-- not rejected until the data-end snapshot. A change to any event after a snapshot can't change
-- that snapshot's row (tests/integration/test_mart_point_in_time.py, test_return_lifecycle_*).
-- Tier precedence: insufficient_data (lines < min_lines) > high > medium > low.
-- =============================================================================================
DROP TABLE IF EXISTS mart.seller_risk_rule_tiers CASCADE;
CREATE TABLE mart.seller_risk_rule_tiers (
    seller_id                 BIGINT         NOT NULL,
    snapshot_date             DATE           NOT NULL,
    window_start              DATE           NOT NULL,
    window_end                DATE           NOT NULL,   -- exclusive
    lines                     INTEGER        NOT NULL,
    defect_lines              INTEGER        NOT NULL,
    seller_fault_cancel_lines INTEGER        NOT NULL,
    late_handling_lines       INTEGER        NOT NULL,
    seller_fault_return_lines INTEGER        NOT NULL,
    verified_reviews          INTEGER        NOT NULL,
    seller_defect_rate        NUMERIC        NULL,
    seller_cancellation_rate  NUMERIC        NULL,
    late_handling_rate        NUMERIC        NULL,
    seller_fault_return_rate  NUMERIC        NULL,
    avg_verified_rating       NUMERIC        NULL,
    risk_tier                 TEXT           NOT NULL,
    breached_high             TEXT[]         NOT NULL,
    breached_medium           TEXT[]         NOT NULL,
    CONSTRAINT pk_seller_risk_rule_tiers PRIMARY KEY (seller_id, snapshot_date),
    CONSTRAINT ck_srrt_tier CHECK (risk_tier IN ('insufficient_data', 'high', 'medium', 'low')),
    CONSTRAINT ck_srrt_rates_null CHECK ((risk_tier = 'insufficient_data') = (seller_defect_rate IS NULL))
);

INSERT INTO mart.seller_risk_rule_tiers (
    seller_id, snapshot_date, window_start, window_end, lines, defect_lines, seller_fault_cancel_lines,
    late_handling_lines, seller_fault_return_lines, verified_reviews, seller_defect_rate,
    seller_cancellation_rate, late_handling_rate, seller_fault_return_rate, avg_verified_rating,
    risk_tier, breached_high, breached_medium
)
WITH p AS (SELECT * FROM mart.kpi_params),
snaps AS (
    SELECT s::date AS snapshot_date,
           (s - p.return_window - p.risk_window)::date AS window_start,
           (s - p.return_window)::date AS window_end
    FROM p, generate_series(
        date_trunc('month', p.window_start_date + p.return_window + p.risk_window) + interval '1 month',
        p.snapshot_date, interval '1 month') AS s
),
grid AS (
    SELECT d.seller_id, sn.* FROM mart.dim_seller d CROSS JOIN snaps sn
    WHERE d.onboarded_date < sn.window_end
),
w AS (
    SELECT sn.snapshot_date, i.seller_id, count(*) AS lines,
        count(*) FILTER (WHERE a.f_cancel) AS f_cancel,
        count(*) FILTER (WHERE a.f_late) AS f_late,
        count(*) FILTER (WHERE a.f_return) AS f_return,
        count(*) FILTER (WHERE a.f_cancel OR a.f_late OR a.f_return OR a.f_review) AS defects
    FROM snaps sn
    CROSS JOIN p
    JOIN mart.fct_order_items i
      ON i.order_ts >= sn.window_start AND i.order_ts < sn.window_end
    -- AS-OF evaluation: each component uses only events observable before snapshot_date
    CROSS JOIN LATERAL (
        SELECT
            -- (a) attributed out-of-stock cancellation that had happened by the snapshot
            coalesce(i.is_seller_fault_cancellation AND i.cancelled_ts < sn.snapshot_date, false) AS f_cancel,
            -- (b) the deadline passed before the snapshot and the line hadn't shipped by it, with the
            --     order still open at the deadline (only events up to the deadline matter)
            coalesce(i.handling_deadline_ts < sn.snapshot_date
                     AND NOT coalesce(i.shipped_ts <= i.handling_deadline_ts, false)
                     AND NOT coalesce(i.cancelled_ts < i.handling_deadline_ts, false), false) AS f_late,
            -- (c) a seller-fault return OBSERVABLE as not rejected at the snapshot: requested before
            --     it and not rejected before it. Pending, approved, received and refunded requests all
            --     count; receipt, approval and refund times do not change (c).
            --     * lifecycle_version 2: rejected_ts is the evidence. A rejection decided at or after
            --       the snapshot is unknown at it, so the request still counts there.
            --     * lifecycle_version 1 (legacy, rejection undated): a request counts as not rejected
            --       at every historical snapshot. Its final status is used only at the data-end
            --       snapshot, where it is observed (the Phase 4 rule, unchanged; never guessed).
            EXISTS (
                SELECT 1 FROM mart.fct_returns r
                WHERE r.order_item_id = i.order_item_id AND r.is_seller_fault
                  AND r.requested_ts < sn.snapshot_date
                  AND CASE WHEN r.lifecycle_version = 2
                           THEN NOT coalesce(r.rejected_ts < sn.snapshot_date, false)
                           ELSE sn.snapshot_date < p.snapshot_date OR NOT r.is_rejected END
            ) AS f_return,
            -- (d) negative verified review posted before the snapshot
            coalesce(i.negative_review_ts < sn.snapshot_date, false) AS f_review
    ) a
    GROUP BY sn.snapshot_date, i.seller_id
),
rv AS (
    SELECT sn.snapshot_date, i.seller_id, count(*) AS n, avg(r.rating) AS avg_rating
    FROM snaps sn
    JOIN mart.fct_order_items i ON i.order_ts >= sn.window_start AND i.order_ts < sn.window_end
    JOIN mart.fct_reviews r ON r.order_item_id = i.order_item_id AND r.review_ts < sn.snapshot_date
    GROUP BY sn.snapshot_date, i.seller_id
),
m AS (
    SELECT g.seller_id, g.snapshot_date, g.window_start, g.window_end,
           coalesce(w.lines, 0) AS lines, coalesce(w.defects, 0) AS defects,
           coalesce(w.f_cancel, 0) AS f_cancel, coalesce(w.f_late, 0) AS f_late,
           coalesce(w.f_return, 0) AS f_return, coalesce(rv.n, 0) AS reviews, rv.avg_rating,
           coalesce(w.lines, 0) >= p.risk_min_lines AS enough
    FROM grid g CROSS JOIN p
    LEFT JOIN w ON w.seller_id = g.seller_id AND w.snapshot_date = g.snapshot_date
    LEFT JOIN rv ON rv.seller_id = g.seller_id AND rv.snapshot_date = g.snapshot_date
),
rates AS (
    SELECT m.*,
           CASE WHEN enough THEN defects::numeric / lines END AS seller_defect_rate,
           CASE WHEN enough THEN f_cancel::numeric / lines END AS seller_cancellation_rate,
           CASE WHEN enough THEN f_late::numeric / lines END AS late_handling_rate,
           CASE WHEN enough THEN f_return::numeric / lines END AS seller_fault_return_rate,
           CASE WHEN enough THEN avg_rating END AS avg_verified_rating
    FROM m
),
long AS (   -- one row per (seller, snapshot, metric) to compare against configured thresholds
    SELECT r.seller_id, r.snapshot_date, t.metric, t.medium, t.high, t.direction,
           CASE t.metric
               WHEN 'seller_defect_rate' THEN r.seller_defect_rate
               WHEN 'seller_cancellation_rate' THEN r.seller_cancellation_rate
               WHEN 'late_handling_rate' THEN r.late_handling_rate
               WHEN 'seller_fault_return_rate' THEN r.seller_fault_return_rate
               WHEN 'avg_verified_rating' THEN r.avg_verified_rating
           END AS value
    FROM rates r CROSS JOIN mart.seller_risk_thresholds t
),
breaches AS (
    SELECT seller_id, snapshot_date,
        coalesce(array_agg(metric ORDER BY metric) FILTER (WHERE
            (direction = 'higher_is_worse' AND value >= high) OR (direction = 'lower_is_worse' AND value <= high)),
            '{}') AS b_high,
        coalesce(array_agg(metric ORDER BY metric) FILTER (WHERE
            (direction = 'higher_is_worse' AND value >= medium) OR (direction = 'lower_is_worse' AND value <= medium)),
            '{}') AS b_medium
    FROM long GROUP BY seller_id, snapshot_date
)
SELECT r.seller_id, r.snapshot_date, r.window_start, r.window_end, r.lines, r.defects, r.f_cancel,
       r.f_late, r.f_return, r.reviews, r.seller_defect_rate, r.seller_cancellation_rate,
       r.late_handling_rate, r.seller_fault_return_rate, r.avg_verified_rating,
       CASE WHEN NOT r.enough THEN 'insufficient_data'
            WHEN cardinality(b.b_high) > 0 THEN 'high'
            WHEN cardinality(b.b_medium) > 0 THEN 'medium'
            ELSE 'low' END,
       CASE WHEN r.enough THEN b.b_high ELSE '{}' END,
       CASE WHEN r.enough THEN b.b_medium ELSE '{}' END
FROM rates r
JOIN breaches b ON b.seller_id = r.seller_id AND b.snapshot_date = r.snapshot_date;

ALTER TABLE mart.seller_risk_rule_tiers
    ADD CONSTRAINT fk_srrt_seller FOREIGN KEY (seller_id) REFERENCES mart.dim_seller (seller_id);

CREATE INDEX ix_srrt_snapshot ON mart.seller_risk_rule_tiers (snapshot_date, risk_tier);
