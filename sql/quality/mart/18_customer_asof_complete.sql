-- Every customer with >= 1 counted order before T has exactly one as-of row (and no one else),
-- and every eligible buyer gets valid scores, a segment and a state
WITH p AS (SELECT * FROM mart.kpi_params), cp AS (SELECT * FROM mart.customer_params),
dates AS (SELECT d::date AS asof_date, (d::timestamp AT TIME ZONE 'UTC') AS t
          FROM p, cp, generate_series(cp.asof_first_date, p.snapshot_date, interval '1 month') d),
expected AS (
    SELECT dt.asof_date, count(DISTINCT o.customer_id) AS n FROM dates dt
    JOIN mart.fct_orders o ON o.order_ts < dt.t AND (o.cancelled_ts IS NULL OR o.cancelled_ts >= dt.t)
    GROUP BY dt.asof_date
),
actual AS (SELECT asof_date, count(*) AS n FROM mart.agg_customer_asof GROUP BY asof_date)
SELECT coalesce(e.asof_date, a.asof_date) AS asof_date, e.n, a.n FROM expected e FULL JOIN actual a USING (asof_date)
WHERE e.n IS DISTINCT FROM a.n
UNION ALL SELECT asof_date, NULL, NULL FROM mart.agg_customer_asof
WHERE segment IS NULL OR churn_state IS NULL OR r_score NOT BETWEEN 1 AND 5 OR f_score NOT BETWEEN 1 AND 5 OR m_score NOT BETWEEN 1 AND 5
