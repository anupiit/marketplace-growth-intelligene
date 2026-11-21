-- =============================================================================================
-- agg_customer_activity_monthly. GRAIN: calendar month (window start month .. last month before
-- the snapshot). Data-end view built on purchase occasions (final order statuses).
--   new        : customer's first occasion is in the month
--   returning  : active in the month and not new
--   reactivated: has an occasion in the month that comes more than H whole days after the previous one
--   newly_churned: the moment recency first exceeds H whole days (last occasion + H + 1 days, with no
--                occasion before it) falls in the month and before the snapshot
-- Value: approved NMV and merchandise of the month's occasions, split new vs returning.
-- =============================================================================================
DROP TABLE IF EXISTS mart.agg_customer_activity_monthly CASCADE;
CREATE TABLE mart.agg_customer_activity_monthly (
    month_start                DATE           NOT NULL,
    active_customers           INTEGER        NOT NULL,
    new_customers              INTEGER        NOT NULL,
    returning_customers        INTEGER        NOT NULL,
    reactivated_customers      INTEGER        NOT NULL,
    newly_churned_customers    INTEGER        NOT NULL,
    occasions                  INTEGER        NOT NULL,
    orders                     INTEGER        NOT NULL,
    nmv_new                    NUMERIC(16,2)  NOT NULL,
    nmv_returning              NUMERIC(16,2)  NOT NULL,
    merchandise_new            NUMERIC(16,2)  NOT NULL,
    merchandise_returning      NUMERIC(16,2)  NOT NULL,
    CONSTRAINT pk_agg_customer_activity_monthly PRIMARY KEY (month_start),
    CONSTRAINT ck_acam_split CHECK (active_customers = new_customers + returning_customers
                                 AND reactivated_customers <= returning_customers AND orders >= occasions)
);

INSERT INTO mart.agg_customer_activity_monthly (
    month_start, active_customers, new_customers, returning_customers, reactivated_customers,
    newly_churned_customers, occasions, orders, nmv_new, nmv_returning, merchandise_new, merchandise_returning
)
WITH p AS (SELECT * FROM mart.kpi_params),
cp AS (SELECT * FROM mart.customer_params),
months AS (
    SELECT m::date AS month_start FROM p,
    generate_series(date_trunc('month', p.window_start_date), date_trunc('month', p.snapshot_date - 1), interval '1 month') m
),
occ AS (
    SELECT o.*, lag(o.occasion_ts) OVER (PARTITION BY o.customer_id ORDER BY o.occasion_seq) AS prev_ts,
           lead(o.occasion_ts) OVER (PARTITION BY o.customer_id ORDER BY o.occasion_seq) AS next_ts,
           first_value(o.occasion_month) OVER (PARTITION BY o.customer_id ORDER BY o.occasion_seq) AS first_month
    FROM mart.fct_purchase_occasions o
),
per_month AS (
    SELECT occasion_month AS month_start,
           count(DISTINCT customer_id) AS active,
           count(DISTINCT customer_id) FILTER (WHERE first_month = occasion_month) AS new_c,
           count(DISTINCT customer_id) FILTER (WHERE prev_ts IS NOT NULL
               AND floor(EXTRACT(EPOCH FROM occasion_ts - prev_ts) / 86400) > cp.inactivity_horizon_days) AS react,
           count(*) AS occasions, sum(order_count) AS orders,
           coalesce(sum(nmv) FILTER (WHERE first_month = occasion_month), 0) AS nmv_new,
           coalesce(sum(nmv) FILTER (WHERE first_month < occasion_month), 0) AS nmv_ret,
           coalesce(sum(merchandise) FILTER (WHERE first_month = occasion_month), 0) AS m_new,
           coalesce(sum(merchandise) FILTER (WHERE first_month < occasion_month), 0) AS m_ret
    FROM occ CROSS JOIN cp GROUP BY occasion_month
),
churn_moments AS (
    SELECT o.customer_id, o.occasion_ts + make_interval(days => cp.inactivity_horizon_days + 1) AS churn_ts
    FROM occ o CROSS JOIN cp
    WHERE o.next_ts IS NULL OR o.next_ts >= o.occasion_ts + make_interval(days => cp.inactivity_horizon_days + 1)
),
churned AS (
    SELECT date_trunc('month', c.churn_ts AT TIME ZONE 'UTC')::date AS month_start, count(DISTINCT c.customer_id) AS n
    FROM churn_moments c CROSS JOIN p WHERE c.churn_ts < p.snapshot_ts GROUP BY 1
)
SELECT m.month_start, coalesce(pm.active, 0), coalesce(pm.new_c, 0), coalesce(pm.active, 0) - coalesce(pm.new_c, 0),
       coalesce(pm.react, 0), coalesce(ch.n, 0), coalesce(pm.occasions, 0), coalesce(pm.orders, 0),
       coalesce(pm.nmv_new, 0), coalesce(pm.nmv_ret, 0), coalesce(pm.m_new, 0), coalesce(pm.m_ret, 0)
FROM months m
LEFT JOIN per_month pm ON pm.month_start = m.month_start
LEFT JOIN churned ch ON ch.month_start = m.month_start;

-- =============================================================================================
-- agg_customer_profile. GRAIN: customer with >= 1 data-end purchase occasion. DATA-END view:
-- value uses approved NMV and platform net revenue (kept separate from merchandise), behaviour uses
-- final order statuses. Not point-in-time; use agg_customer_asof for history.
-- =============================================================================================
DROP TABLE IF EXISTS mart.agg_customer_profile CASCADE;
CREATE TABLE mart.agg_customer_profile (
    customer_id                       BIGINT         NOT NULL,
    occasions                         INTEGER        NOT NULL,
    orders                            INTEGER        NOT NULL,
    first_occasion_ts                 TIMESTAMPTZ    NOT NULL,
    last_occasion_ts                  TIMESTAMPTZ    NOT NULL,
    tenure_days                       INTEGER        NOT NULL,
    recency_days                      INTEGER        NOT NULL,
    merchandise_total                 NUMERIC(16,2)  NOT NULL,   -- before refunds
    nmv_total                         NUMERIC(16,2)  NOT NULL,   -- approved NMV (historical CLV)
    net_revenue_total                 NUMERIC(22,6)  NOT NULL,   -- platform commission revenue
    is_nonpositive_nmv                BOOLEAN        NOT NULL,
    aov_merchandise                   NUMERIC        NOT NULL,   -- merchandise / orders (approved AOV basis)
    avg_items_per_order               NUMERIC        NOT NULL,
    avg_lines_per_order               NUMERIC        NOT NULL,
    avg_sellers_per_order             NUMERIC        NOT NULL,
    first_occasion_nmv                NUMERIC(16,2)  NOT NULL,
    repeat_nmv                        NUMERIC(16,2)  NOT NULL,
    repeat_nmv_share                  NUMERIC        NULL,       -- NULL when nmv_total <= 0
    occasions_per_30d                 NUMERIC        NULL,       -- NULL when tenure < new_customer_window_days
    median_gap_days                   NUMERIC        NULL,       -- NULL with < 2 occasions
    primary_category_id               BIGINT         NOT NULL,
    primary_category_share            NUMERIC        NULL,
    category_count                    INTEGER        NOT NULL,
    registered_sessions               INTEGER        NOT NULL,   -- eligible sessions logged in as the customer
    registered_converted_sessions     INTEGER        NOT NULL,
    registered_session_conversion     NUMERIC        NULL,       -- lower bound: anonymous browsing isn't linked
    segment_at_snapshot               TEXT           NOT NULL,
    churn_state_at_snapshot           TEXT           NOT NULL,
    CONSTRAINT pk_agg_customer_profile PRIMARY KEY (customer_id),
    CONSTRAINT ck_acp_value CHECK (is_nonpositive_nmv = (nmv_total <= 0) AND repeat_nmv = nmv_total - first_occasion_nmv
                                AND orders >= occasions AND occasions >= 1)
);

INSERT INTO mart.agg_customer_profile (
    customer_id, occasions, orders, first_occasion_ts, last_occasion_ts, tenure_days, recency_days,
    merchandise_total, nmv_total, net_revenue_total, is_nonpositive_nmv, aov_merchandise,
    avg_items_per_order, avg_lines_per_order, avg_sellers_per_order, first_occasion_nmv, repeat_nmv,
    repeat_nmv_share, occasions_per_30d, median_gap_days, primary_category_id, primary_category_share,
    category_count, registered_sessions, registered_converted_sessions, registered_session_conversion,
    segment_at_snapshot, churn_state_at_snapshot
)
WITH p AS (SELECT * FROM mart.kpi_params),
cp AS (SELECT * FROM mart.customer_params),
occ AS (
    SELECT customer_id, count(*) AS occasions, sum(order_count) AS orders, min(occasion_ts) AS first_ts,
           max(occasion_ts) AS last_ts, sum(merchandise) AS merch, sum(nmv) AS nmv, sum(net_revenue) AS rev,
           sum(nmv) FILTER (WHERE occasion_seq = 1) AS first_nmv
    FROM mart.fct_purchase_occasions GROUP BY customer_id
),
ord AS (
    SELECT customer_id, avg(item_quantity::numeric) AS items, avg(line_count::numeric) AS lines,
           avg(seller_count::numeric) AS sellers
    FROM mart.fct_orders WHERE NOT is_cancelled GROUP BY customer_id
),
gaps AS (
    SELECT customer_id, percentile_cont(0.5) WITHIN GROUP (ORDER BY gap_days) AS med
    FROM mart.fct_purchase_intervals WHERE NOT is_censored GROUP BY customer_id
),
cat AS (
    SELECT i.customer_id, dp.top_category_id, sum(i.line_total) AS v
    FROM mart.fct_order_items i JOIN mart.dim_product dp ON dp.product_id = i.product_id
    WHERE NOT i.is_cancelled_order GROUP BY i.customer_id, dp.top_category_id
),
cat_top AS (
    SELECT customer_id, count(*) AS n, (array_agg(top_category_id ORDER BY v DESC, top_category_id))[1] AS top_cat,
           max(v) AS top_v, sum(v) AS total_v
    FROM cat GROUP BY customer_id
),
ses AS (
    SELECT customer_id, count(*) FILTER (WHERE is_eligible) AS n, count(*) FILTER (WHERE is_converted) AS conv
    FROM mart.fct_sessions WHERE customer_id IS NOT NULL GROUP BY customer_id
),
cur AS (
    SELECT a.customer_id, a.segment, a.churn_state FROM mart.agg_customer_asof a CROSS JOIN p
    WHERE a.asof_date = p.snapshot_date
),
j AS (
    SELECT o.*, d.items, d.lines, d.sellers, g.med, ct.n AS n_cat, ct.top_cat, ct.top_v, ct.total_v,
           coalesce(s.n, 0) AS ses_n, coalesce(s.conv, 0) AS ses_conv, cur.segment, cur.churn_state,
           floor(EXTRACT(EPOCH FROM p.snapshot_ts - o.first_ts) / 86400)::int AS tenure,
           floor(EXTRACT(EPOCH FROM p.snapshot_ts - o.last_ts) / 86400)::int AS recency,
           cp.new_customer_window_days AS min_tenure
    FROM occ o CROSS JOIN p CROSS JOIN cp
    JOIN ord d ON d.customer_id = o.customer_id
    JOIN cat_top ct ON ct.customer_id = o.customer_id
    JOIN cur ON cur.customer_id = o.customer_id
    LEFT JOIN gaps g ON g.customer_id = o.customer_id
    LEFT JOIN ses s ON s.customer_id = o.customer_id
)
SELECT customer_id, occasions, orders, first_ts, last_ts, tenure, recency, merch, nmv, rev, nmv <= 0,
       merch / orders, items, lines, sellers, first_nmv, nmv - first_nmv,
       CASE WHEN nmv > 0 THEN (nmv - first_nmv) / nmv END,
       CASE WHEN tenure >= min_tenure THEN occasions * 30.0 / tenure END,
       med::numeric, top_cat, CASE WHEN total_v > 0 THEN top_v / total_v END, n_cat,
       ses_n, ses_conv, CASE WHEN ses_n > 0 THEN ses_conv::numeric / ses_n END, segment, churn_state
FROM j;

ALTER TABLE mart.agg_customer_profile
    ADD CONSTRAINT fk_acp_customer FOREIGN KEY (customer_id) REFERENCES mart.dim_customer (customer_id);
