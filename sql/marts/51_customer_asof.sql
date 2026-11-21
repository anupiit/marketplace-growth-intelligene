-- =============================================================================================
-- agg_customer_asof. GRAIN: customer x as-of date T (first of each month, from asof_first_date
-- through the data-end snapshot) for every customer with >= 1 purchase occasion before T.
--
-- STRICTLY POINT-IN-TIME. Everything is rebuilt from order-level events before T:
--   * an order counts at T if order_ts < T and it wasn't cancelled before T (cancelled_ts >= T or NULL),
--   * occasions = those orders grouped by bridge_order_occasion.occasion_id (stable ids),
--   * value = merchandise (line totals after discounts, BEFORE refunds: refunds are undated),
--   * the monetary quantile is ranked within T's own buyer population,
--   * category preference uses only the lines of orders that count at T.
-- No end-of-data lifetime field of dim_customer is used. Whole days: floor((T - ts) / 1 day).
-- =============================================================================================
DROP TABLE IF EXISTS mart.agg_customer_asof CASCADE;
CREATE TABLE mart.agg_customer_asof (
    asof_date               DATE           NOT NULL,
    customer_id             BIGINT         NOT NULL,
    first_occasion_ts       TIMESTAMPTZ    NOT NULL,
    last_occasion_ts        TIMESTAMPTZ    NOT NULL,
    tenure_days             INTEGER        NOT NULL,
    recency_days            INTEGER        NOT NULL,
    frequency               INTEGER        NOT NULL,   -- purchase occasions before T
    orders                  INTEGER        NOT NULL,   -- orders counted at T
    merchandise_value       NUMERIC(16,2)  NOT NULL,   -- historical as-of value (before refunds)
    is_nonpositive_value    BOOLEAN        NOT NULL,
    r_score                 SMALLINT       NOT NULL,
    f_score                 SMALLINT       NOT NULL,
    m_score                 SMALLINT       NOT NULL,
    segment                 TEXT           NOT NULL,
    churn_state             TEXT           NOT NULL,   -- immature | active | observed_churned
    primary_category_id     BIGINT         NULL,       -- top-level, by merchandise; tie -> lowest id
    primary_category_share  NUMERIC        NULL,       -- NULL when the value is <= 0
    category_count          INTEGER        NOT NULL,
    CONSTRAINT pk_agg_customer_asof PRIMARY KEY (asof_date, customer_id),
    CONSTRAINT ck_aca_scores CHECK (r_score BETWEEN 1 AND 5 AND f_score BETWEEN 1 AND 5 AND m_score BETWEEN 1 AND 5),
    CONSTRAINT ck_aca_days CHECK (recency_days >= 0 AND tenure_days >= recency_days),
    CONSTRAINT ck_aca_freq CHECK (frequency >= 1 AND orders >= frequency),
    CONSTRAINT ck_aca_state CHECK (churn_state IN ('immature', 'active', 'observed_churned')),
    CONSTRAINT ck_aca_nonpositive CHECK (is_nonpositive_value = (merchandise_value <= 0)
                                      AND (NOT is_nonpositive_value OR m_score = 1))
);

INSERT INTO mart.agg_customer_asof (
    asof_date, customer_id, first_occasion_ts, last_occasion_ts, tenure_days, recency_days, frequency,
    orders, merchandise_value, is_nonpositive_value, r_score, f_score, m_score, segment, churn_state,
    primary_category_id, primary_category_share, category_count
)
WITH p AS (SELECT * FROM mart.kpi_params),
cp AS (SELECT * FROM mart.customer_params),
dates AS (
    SELECT d::date AS asof_date, (d::timestamp AT TIME ZONE 'UTC') AS asof_ts
    FROM p, cp, generate_series(cp.asof_first_date, p.snapshot_date, interval '1 month') AS d
),
counted AS (   -- orders counted at each as-of date (point-in-time status)
    SELECT dt.asof_date, dt.asof_ts, o.order_id, o.customer_id, o.order_ts, o.merchandise_net, b.occasion_id
    FROM dates dt
    JOIN mart.fct_orders o ON o.order_ts < dt.asof_ts AND (o.cancelled_ts IS NULL OR o.cancelled_ts >= dt.asof_ts)
    JOIN mart.bridge_order_occasion b ON b.order_id = o.order_id
),
occ AS (
    SELECT asof_date, asof_ts, customer_id, occasion_id, min(order_ts) AS ts, count(*) AS n_orders
    FROM counted GROUP BY asof_date, asof_ts, customer_id, occasion_id
),
cust AS (
    SELECT o.asof_date, o.asof_ts, o.customer_id, min(o.ts) AS first_ts, max(o.ts) AS last_ts,
           count(*) AS freq, sum(o.n_orders) AS orders
    FROM occ o GROUP BY o.asof_date, o.asof_ts, o.customer_id
),
val AS (
    SELECT asof_date, customer_id, sum(merchandise_net) AS value FROM counted GROUP BY asof_date, customer_id
),
cat AS (   -- point-in-time category preference
    SELECT c.asof_date, c.customer_id, dp.top_category_id, sum(i.line_total) AS v
    FROM counted c
    JOIN mart.fct_order_items i ON i.order_id = c.order_id
    JOIN mart.dim_product dp ON dp.product_id = i.product_id
    GROUP BY c.asof_date, c.customer_id, dp.top_category_id
),
cat_top AS (
    SELECT asof_date, customer_id, count(*) AS n_cat,
           (array_agg(top_category_id ORDER BY v DESC, top_category_id))[1] AS top_cat,
           max(v) AS top_v
    FROM cat GROUP BY asof_date, customer_id
),
base AS (
    SELECT c.asof_date, c.customer_id, c.first_ts, c.last_ts, c.freq, c.orders, v.value,
           floor(EXTRACT(EPOCH FROM c.asof_ts - c.first_ts) / 86400)::int AS tenure,
           floor(EXTRACT(EPOCH FROM c.asof_ts - c.last_ts) / 86400)::int AS recency,
           ct.top_cat, ct.top_v, ct.n_cat
    FROM cust c
    JOIN val v ON v.asof_date = c.asof_date AND v.customer_id = c.customer_id
    JOIN cat_top ct ON ct.asof_date = c.asof_date AND ct.customer_id = c.customer_id
),
scored AS (
    SELECT b.*,
        (5 - (SELECT count(*) FROM unnest(cp.recency_band_max_days) e WHERE b.recency > e))::smallint AS r,
        (1 + (SELECT count(*) FROM unnest(cp.frequency_score_min_occasions) e WHERE b.freq >= e))::smallint AS f,
        CASE WHEN b.value <= 0 THEN 1
             ELSE 1 + (cp.monetary_quantiles * (rank() OVER w_pos - 1)) / count(*) OVER w_pos_all
        END::smallint AS m,
        cp.inactivity_horizon_days AS h
    FROM base b CROSS JOIN cp
    WINDOW w_pos AS (PARTITION BY b.asof_date, b.value > 0 ORDER BY b.value),
           w_pos_all AS (PARTITION BY b.asof_date, b.value > 0)
)
SELECT s.asof_date, s.customer_id, s.first_ts, s.last_ts, s.tenure, s.recency, s.freq, s.orders, s.value,
       s.value <= 0, s.r, s.f, s.m, seg.segment,
       CASE WHEN s.tenure < s.h THEN 'immature' WHEN s.recency <= s.h THEN 'active' ELSE 'observed_churned' END,
       s.top_cat, CASE WHEN s.value > 0 THEN s.top_v / s.value END, s.n_cat
FROM scored s
CROSS JOIN LATERAL (
    SELECT r.segment FROM mart.customer_segment_rules r
    WHERE (r.recency_days_min IS NULL OR s.recency >= r.recency_days_min)
      AND (r.recency_days_max IS NULL OR s.recency <= r.recency_days_max)
      AND (r.tenure_days_min IS NULL OR s.tenure >= r.tenure_days_min)
      AND (r.tenure_days_max IS NULL OR s.tenure <= r.tenure_days_max)
      AND (r.r_min IS NULL OR s.r >= r.r_min) AND (r.r_max IS NULL OR s.r <= r.r_max)
      AND (r.f_min IS NULL OR s.f >= r.f_min) AND (r.f_max IS NULL OR s.f <= r.f_max)
      AND (r.m_min IS NULL OR s.m >= r.m_min) AND (r.m_max IS NULL OR s.m <= r.m_max)
    ORDER BY r.priority LIMIT 1
) seg;

ALTER TABLE mart.agg_customer_asof
    ADD CONSTRAINT fk_aca_customer FOREIGN KEY (customer_id) REFERENCES mart.dim_customer (customer_id),
    ADD CONSTRAINT fk_aca_date FOREIGN KEY (asof_date) REFERENCES mart.dim_date (date_key);
CREATE INDEX ix_aca_customer ON mart.agg_customer_asof (customer_id, asof_date);
