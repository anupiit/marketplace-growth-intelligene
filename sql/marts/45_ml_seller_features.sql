-- =============================================================================================
-- ml_seller_features. GRAIN: seller x snapshot_date T (exactly the rows of seller_risk_rule_tiers).
-- Phase 5C model inputs. STRICTLY POINT-IN-TIME: every value uses only events with a timestamp
-- strictly before T (snapshot_date 00:00 UTC; the transform runs with TimeZone = UTC).
--   * Activity window W = lines ordered in [T - feature_window_days, T).
--   * A line's later events count only if they happened before T: cancellation (cancelled_ts),
--     shipping (shipped_ts), delivery (delivered_ts), return request/rejection (requested_ts,
--     rejected_ts; legacy lifecycle rows as in sql/marts/41), verified review (review_ts).
--   * Data-end flags (is_late_handling, is_on_time, has_return_request, ...) are NOT used; each is
--     recomputed from timestamps. No lifetime/data-end seller attribute is used (seller_tier,
--     product counts and is_active are excluded: no effective date). No identifiers are features.
--   * policy_* columns copy the approved, point-in-time rule metrics of seller_risk_rule_tiers at T
--     (window [T - 120 d, T - 30 d)). The rule tier itself is NOT stored here.
-- Ratios are NULL when their denominator is 0 (no observation, never a fabricated 0).
-- =============================================================================================
DROP TABLE IF EXISTS mart.ml_seller_features CASCADE;
CREATE TABLE mart.ml_seller_features (
    seller_id                  BIGINT         NOT NULL,
    snapshot_date              DATE           NOT NULL,
    feature_window_start       DATE           NOT NULL,   -- T - feature_window_days (inclusive)
    -- volume and value (lines ordered in W)
    lines_90d                  INTEGER        NOT NULL,
    orders_90d                 INTEGER        NOT NULL,
    units_90d                  INTEGER        NOT NULL,
    gmv_90d                    NUMERIC(16,2)  NOT NULL,   -- list price x quantity
    merchandise_90d            NUMERIC(16,2)  NOT NULL,   -- after discounts, before refunds
    avg_line_value             NUMERIC        NULL,
    lines_recent               INTEGER        NOT NULL,   -- ordered in [T - trend_recent_days, T)
    lines_early                INTEGER        NOT NULL,   -- ordered in [T - window, T - window + trend_recent_days)
    volume_trend               NUMERIC        NULL,       -- (recent - early) / lines_90d
    multi_seller_line_share    NUMERIC        NULL,
    -- cancellations observed before T
    cancelled_line_rate        NUMERIC        NULL,       -- order cancelled before T / lines
    fault_cancel_rate          NUMERIC        NULL,       -- attributed seller-fault cancellation before T / lines
    -- handling (approved COD / prepaid clock)
    handling_due_lines         INTEGER        NOT NULL,   -- handling deadline before T
    late_handling_rate         NUMERIC        NULL,       -- late per the approved rule / handling_due_lines
    open_overdue_share         NUMERIC        NULL,       -- deadline passed, not shipped and order open at T
    avg_handling_hours         NUMERIC        NULL,       -- shipped before T: shipped_ts - handling_start_ts
    -- returns observable at T
    delivered_lines            INTEGER        NOT NULL,   -- delivered before T
    fault_return_rate          NUMERIC        NULL,       -- seller-fault request not rejected before T / delivered_lines
    return_request_rate        NUMERIC        NULL,       -- any-reason request not rejected before T / delivered_lines
    return_rejected_share      NUMERIC        NULL,       -- rejected before T / requested before T (dated lifecycle rows only)
    -- verified reviews posted before T on W lines
    verified_reviews           INTEGER        NOT NULL,
    review_rate                NUMERIC        NULL,       -- verified_reviews / delivered_lines
    avg_rating                 NUMERIC        NULL,
    negative_review_share      NUMERIC        NULL,
    -- delivery (shipments of W orders)
    due_shipments              INTEGER        NOT NULL,   -- delivered before T, or promised date before T
    on_time_rate               NUMERIC        NULL,       -- delivered before T on/before the promised date / due
    avg_delivery_days          NUMERIC        NULL,       -- delivered before T: delivered_ts - order_ts
    -- composition and tenure
    main_top_category          TEXT           NULL,       -- most lines in W; tie -> lowest category id
    top_category_share         NUMERIC        NULL,
    category_count             INTEGER        NOT NULL,
    tenure_days                INTEGER        NOT NULL,   -- floor((T - onboarded_ts) / 1 day)
    -- approved point-in-time policy metrics at T (inputs of the rule, not its tier)
    policy_lines               INTEGER        NOT NULL,
    policy_defect_rate         NUMERIC        NULL,
    policy_cancellation_rate   NUMERIC        NULL,
    policy_late_handling_rate  NUMERIC        NULL,
    policy_fault_return_rate   NUMERIC        NULL,
    policy_avg_rating          NUMERIC        NULL,
    policy_verified_reviews    INTEGER        NOT NULL,
    CONSTRAINT pk_ml_seller_features PRIMARY KEY (seller_id, snapshot_date),
    CONSTRAINT ck_msf_counts CHECK (orders_90d <= lines_90d AND handling_due_lines <= lines_90d
        AND delivered_lines <= lines_90d AND lines_recent + lines_early <= lines_90d),
    CONSTRAINT ck_msf_rates CHECK (
        coalesce(cancelled_line_rate, 0) BETWEEN 0 AND 1 AND coalesce(fault_cancel_rate, 0) BETWEEN 0 AND 1
        AND coalesce(late_handling_rate, 0) BETWEEN 0 AND 1 AND coalesce(fault_return_rate, 0) BETWEEN 0 AND 1
        AND coalesce(return_request_rate, 0) BETWEEN 0 AND 1 AND coalesce(on_time_rate, 0) BETWEEN 0 AND 1)
);

INSERT INTO mart.ml_seller_features
WITH p AS (SELECT * FROM mart.kpi_params),
mp AS (SELECT * FROM mart.ml_params),
grid AS (   -- exactly the seller x snapshot rows of the approved rule table
    SELECT t.seller_id, t.snapshot_date, t.snapshot_date::timestamptz AS ts,
           t.snapshot_date::timestamptz - make_interval(days => mp.feature_window_days) AS w0,
           t.snapshot_date::timestamptz - make_interval(days => mp.trend_recent_days) AS recent0,
           t.snapshot_date::timestamptz
               - make_interval(days => mp.feature_window_days - mp.trend_recent_days) AS early1,
           t.lines AS policy_lines, t.seller_defect_rate, t.seller_cancellation_rate,
           t.late_handling_rate AS policy_late, t.seller_fault_return_rate, t.avg_verified_rating,
           t.verified_reviews AS policy_reviews
    FROM mart.seller_risk_rule_tiers t CROSS JOIN mp
),
li AS (     -- W lines with their point-in-time line flags
    SELECT g.seller_id, g.snapshot_date, i.order_item_id, i.order_id, i.quantity, i.gross_value,
           i.line_total, i.order_ts, dp.top_category_id, dp.top_category_name,
           i.order_ts >= g.recent0 AS is_recent, i.order_ts < g.early1 AS is_early,
           i.order_seller_count > 1 AS multi_seller,
           coalesce(i.cancelled_ts < g.ts, false) AS cancelled,
           coalesce(i.is_seller_fault_cancellation AND i.cancelled_ts < g.ts, false) AS fault_cancel,
           coalesce(i.handling_deadline_ts < g.ts, false) AS handling_due,
           -- the approved late rule (sql/marts/41 component b), judged on events up to the deadline
           coalesce(i.handling_deadline_ts < g.ts
                    AND NOT coalesce(i.shipped_ts <= i.handling_deadline_ts, false)
                    AND NOT coalesce(i.cancelled_ts < i.handling_deadline_ts, false), false) AS late,
           coalesce(i.handling_deadline_ts < g.ts AND NOT coalesce(i.shipped_ts < g.ts, false)
                    AND NOT coalesce(i.cancelled_ts < g.ts, false), false) AS open_overdue,
           CASE WHEN i.shipped_ts < g.ts AND i.handling_start_ts IS NOT NULL
                THEN EXTRACT(EPOCH FROM i.shipped_ts - i.handling_start_ts) / 3600 END AS handling_hours,
           coalesce(i.delivered_ts < g.ts, false) AS delivered,
           EXISTS (SELECT 1 FROM mart.fct_returns r
                   WHERE r.order_item_id = i.order_item_id AND r.is_seller_fault AND r.requested_ts < g.ts
                     AND CASE WHEN r.lifecycle_version = 2 THEN NOT coalesce(r.rejected_ts < g.ts, false)
                              ELSE g.snapshot_date < p.snapshot_date OR NOT r.is_rejected END) AS fault_return,
           EXISTS (SELECT 1 FROM mart.fct_returns r
                   WHERE r.order_item_id = i.order_item_id AND r.requested_ts < g.ts
                     AND CASE WHEN r.lifecycle_version = 2 THEN NOT coalesce(r.rejected_ts < g.ts, false)
                              ELSE g.snapshot_date < p.snapshot_date OR NOT r.is_rejected END) AS return_request
    FROM grid g
    CROSS JOIN p
    JOIN mart.fct_order_items i ON i.seller_id = g.seller_id AND i.order_ts >= g.w0 AND i.order_ts < g.ts
    JOIN mart.dim_product dp ON dp.product_id = i.product_id
),
agg AS (
    SELECT seller_id, snapshot_date, count(*) AS n, count(DISTINCT order_id) AS orders,
           sum(quantity) AS units, sum(gross_value) AS gmv, sum(line_total) AS merch,
           count(*) FILTER (WHERE is_recent) AS recent, count(*) FILTER (WHERE is_early) AS early,
           count(*) FILTER (WHERE multi_seller) AS multi, count(*) FILTER (WHERE cancelled) AS cancelled,
           count(*) FILTER (WHERE fault_cancel) AS fault_cancel,
           count(*) FILTER (WHERE handling_due) AS h_due, count(*) FILTER (WHERE late) AS late,
           count(*) FILTER (WHERE open_overdue) AS overdue, avg(handling_hours) AS h_hours,
           count(*) FILTER (WHERE delivered) AS delivered,
           count(*) FILTER (WHERE delivered AND fault_return) AS fault_return,
           count(*) FILTER (WHERE delivered AND return_request) AS return_request,
           count(DISTINCT top_category_id) AS n_cat
    FROM li GROUP BY seller_id, snapshot_date
),
cat AS (
    SELECT DISTINCT ON (seller_id, snapshot_date) seller_id, snapshot_date, top_category_name, n_lines
    FROM (SELECT seller_id, snapshot_date, top_category_id, top_category_name, count(*) AS n_lines
          FROM li GROUP BY 1, 2, 3, 4) x
    ORDER BY seller_id, snapshot_date, n_lines DESC, top_category_id
),
rej AS (    -- dated lifecycle rows only: legacy rejections are undated and stay unknown
    SELECT g.seller_id, g.snapshot_date, count(*) AS requested,
           count(*) FILTER (WHERE r.rejected_ts < g.ts) AS rejected
    FROM grid g
    JOIN mart.fct_order_items i ON i.seller_id = g.seller_id AND i.order_ts >= g.w0 AND i.order_ts < g.ts
    JOIN mart.fct_returns r ON r.order_item_id = i.order_item_id
    WHERE r.lifecycle_version = 2 AND r.requested_ts < g.ts
    GROUP BY 1, 2
),
rv AS (
    SELECT g.seller_id, g.snapshot_date, count(*) AS n, avg(v.rating) AS rating,
           count(*) FILTER (WHERE v.is_negative) AS neg
    FROM grid g
    JOIN mart.fct_order_items i ON i.seller_id = g.seller_id AND i.order_ts >= g.w0 AND i.order_ts < g.ts
    JOIN mart.fct_reviews v ON v.order_item_id = i.order_item_id AND v.review_ts < g.ts
    GROUP BY 1, 2
),
sh AS (     -- approved on-time rule with the snapshot replaced by T
    SELECT g.seller_id, g.snapshot_date,
           count(*) FILTER (WHERE s.delivered_ts < g.ts OR s.promised_delivery_date < g.snapshot_date) AS due,
           count(*) FILTER (WHERE s.delivered_ts < g.ts AND s.delivered_date <= s.promised_delivery_date) AS on_time,
           avg(EXTRACT(EPOCH FROM s.delivered_ts - s.order_ts) / 86400) FILTER (WHERE s.delivered_ts < g.ts) AS d_days
    FROM grid g
    JOIN mart.fct_shipments s ON s.seller_id = g.seller_id AND s.order_ts >= g.w0 AND s.order_ts < g.ts
    GROUP BY 1, 2
)
SELECT g.seller_id, g.snapshot_date, g.w0::date,
       coalesce(a.n, 0), coalesce(a.orders, 0), coalesce(a.units, 0), coalesce(a.gmv, 0), coalesce(a.merch, 0),
       a.merch / nullif(a.n, 0),
       coalesce(a.recent, 0), coalesce(a.early, 0), (a.recent - a.early)::numeric / nullif(a.n, 0),
       a.multi::numeric / nullif(a.n, 0),
       a.cancelled::numeric / nullif(a.n, 0), a.fault_cancel::numeric / nullif(a.n, 0),
       coalesce(a.h_due, 0), a.late::numeric / nullif(a.h_due, 0), a.overdue::numeric / nullif(a.h_due, 0),
       a.h_hours,
       coalesce(a.delivered, 0), a.fault_return::numeric / nullif(a.delivered, 0),
       a.return_request::numeric / nullif(a.delivered, 0), rej.rejected::numeric / nullif(rej.requested, 0),
       coalesce(rv.n, 0), coalesce(rv.n, 0)::numeric / nullif(a.delivered, 0), rv.rating, rv.neg::numeric / nullif(rv.n, 0),
       coalesce(sh.due, 0), sh.on_time::numeric / nullif(sh.due, 0), sh.d_days,
       cat.top_category_name, cat.n_lines::numeric / nullif(a.n, 0), coalesce(a.n_cat, 0),
       floor(EXTRACT(EPOCH FROM g.ts - s.onboarded_ts) / 86400)::int,
       g.policy_lines, g.seller_defect_rate, g.seller_cancellation_rate, g.policy_late,
       g.seller_fault_return_rate, g.avg_verified_rating, g.policy_reviews
FROM grid g
JOIN mart.dim_seller s ON s.seller_id = g.seller_id
LEFT JOIN agg a ON a.seller_id = g.seller_id AND a.snapshot_date = g.snapshot_date
LEFT JOIN cat ON cat.seller_id = g.seller_id AND cat.snapshot_date = g.snapshot_date
LEFT JOIN rej ON rej.seller_id = g.seller_id AND rej.snapshot_date = g.snapshot_date
LEFT JOIN rv ON rv.seller_id = g.seller_id AND rv.snapshot_date = g.snapshot_date
LEFT JOIN sh ON sh.seller_id = g.seller_id AND sh.snapshot_date = g.snapshot_date;

ALTER TABLE mart.ml_seller_features
    ADD CONSTRAINT fk_msf_tiers FOREIGN KEY (seller_id, snapshot_date)
        REFERENCES mart.seller_risk_rule_tiers (seller_id, snapshot_date);
