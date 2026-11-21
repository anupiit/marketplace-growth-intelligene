-- =============================================================================================
-- agg_customer_cohorts. GRAIN: cohort_month x months_since_first_order.
--
-- cohort_retention_rate (KPI catalog): active_customers(cohort, N) / cohort_size, where active means
-- >= 1 non-cancelled order in calendar month cohort_month + N. The denominator is the FIXED cohort size.
-- Right-censoring: the full triangle is materialized, and a cell whose calendar month isn't fully
-- observed by the snapshot has is_fully_observed = false with NULL measures (never 0).
-- =============================================================================================
DROP TABLE IF EXISTS mart.agg_customer_cohorts CASCADE;
CREATE TABLE mart.agg_customer_cohorts (
    cohort_month                 DATE           NOT NULL,
    months_since_first_order     INTEGER        NOT NULL,
    activity_month               DATE           NOT NULL,   -- cohort_month + N months
    cohort_size                  INTEGER        NOT NULL,
    is_fully_observed            BOOLEAN        NOT NULL,   -- activity_month + 1 month <= snapshot
    active_customers             INTEGER        NULL,
    retention_rate               NUMERIC         NULL,
    period_nmv                   NUMERIC(16,2)  NULL,       -- cohort NMV of orders placed in activity_month
    cumulative_nmv               NUMERIC(16,2)  NULL,       -- months 0..N
    cumulative_nmv_per_customer  NUMERIC         NULL,
    CONSTRAINT pk_agg_customer_cohorts PRIMARY KEY (cohort_month, months_since_first_order),
    CONSTRAINT ck_acc_n CHECK (months_since_first_order >= 0),
    CONSTRAINT ck_acc_bounds CHECK (retention_rate IS NULL OR retention_rate BETWEEN 0 AND 1),
    CONSTRAINT ck_acc_active CHECK (active_customers IS NULL OR active_customers <= cohort_size),
    CONSTRAINT ck_acc_censoring CHECK (is_fully_observed = (active_customers IS NOT NULL)
                                   AND is_fully_observed = (retention_rate IS NOT NULL)
                                   AND is_fully_observed = (period_nmv IS NOT NULL))
);

INSERT INTO mart.agg_customer_cohorts (
    cohort_month, months_since_first_order, activity_month, cohort_size, is_fully_observed,
    active_customers, retention_rate, period_nmv, cumulative_nmv, cumulative_nmv_per_customer
)
WITH p AS (SELECT * FROM mart.kpi_params),
cohorts AS (
    SELECT cohort_month, count(*) AS cohort_size
    FROM mart.dim_customer WHERE cohort_month IS NOT NULL GROUP BY cohort_month
),
span AS (   -- triangle width: from the first cohort to the snapshot month
    SELECT ((EXTRACT(YEAR FROM age(date_trunc('month', p.snapshot_date), min(c.cohort_month))) * 12
           + EXTRACT(MONTH FROM age(date_trunc('month', p.snapshot_date), min(c.cohort_month)))))::int AS max_n
    FROM cohorts c CROSS JOIN p GROUP BY p.snapshot_date
),
grid AS (
    SELECT c.cohort_month, n, (c.cohort_month + make_interval(months => n))::date AS activity_month,
           c.cohort_size
    FROM cohorts c CROSS JOIN span CROSS JOIN generate_series(0, span.max_n) AS n
),
activity AS (   -- one row per (cohort, activity month): distinct active customers and NMV
    SELECT d.cohort_month, o.order_month AS activity_month,
           count(DISTINCT o.customer_id) AS active_customers, sum(o.nmv) AS nmv
    FROM mart.fct_orders o
    JOIN mart.dim_customer d ON d.customer_id = o.customer_id
    WHERE NOT o.is_cancelled
    GROUP BY d.cohort_month, o.order_month
),
cells AS (
    SELECT g.*, (g.activity_month + interval '1 month') <= p.snapshot_ts AS observed,
           coalesce(a.active_customers, 0) AS active, coalesce(a.nmv, 0) AS nmv
    FROM grid g CROSS JOIN p
    LEFT JOIN activity a ON a.cohort_month = g.cohort_month AND a.activity_month = g.activity_month
)
SELECT
    cohort_month, n, activity_month, cohort_size, observed,
    CASE WHEN observed THEN active END,
    CASE WHEN observed THEN active::numeric / cohort_size END,
    CASE WHEN observed THEN nmv END,
    CASE WHEN observed THEN sum(nmv) OVER w END,
    CASE WHEN observed THEN sum(nmv) OVER w / cohort_size END
FROM cells
WINDOW w AS (PARTITION BY cohort_month ORDER BY n ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW);
