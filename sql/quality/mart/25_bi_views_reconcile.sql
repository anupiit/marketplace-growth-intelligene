-- Phase 6 Power BI views reconcile to their sources (offending checks):
--  * bi_sessions_daily totals = fct_sessions / agg_daily_kpis funnel totals
--  * bi_seller_risk_latest = one row per seller of the data-end rule tiers; tier counts equal;
--    every scored row equals the current model's stored prediction; nothing is scored outside
--    the model population (low/medium at T); a probability is shown only from a model trained
--    on the loaded dataset run (stale predictions are withdrawn, never shown as current)
--  * bi_customer_profile = agg_customer_profile row for row; purchase dates = the customer's first /
--    last UTC occasion_date (fct_purchase_occasions)
WITH s AS (
    SELECT sum(sessions) n, sum(eligible_sessions) e, sum(converted_sessions) c, sum(cart_sessions) k,
           sum(abandoned_cart_sessions) a
    FROM mart.bi_sessions_daily
),
d AS (
    SELECT sum(eligible_sessions) e, sum(converted_sessions) c, sum(cart_sessions) k,
           sum(abandoned_cart_sessions) a
    FROM mart.agg_daily_kpis
),
r AS (
    SELECT count(*) n, count(DISTINCT seller_id) sellers,
           count(*) FILTER (WHERE ml_status = 'scored' AND risk_tier NOT IN ('low', 'medium')) scored_outside,
           count(*) FILTER (WHERE ml_status = 'scored' AND (ml_probability < 0 OR ml_probability > 1)) bad_p
    FROM mart.bi_seller_risk_latest
),
t AS (
    SELECT count(*) n FROM mart.seller_risk_rule_tiers t JOIN mart.kpi_params p ON t.snapshot_date = p.snapshot_date
)
SELECT 'sessions_total' AS check_name FROM s WHERE s.n <> (SELECT count(*) FROM mart.fct_sessions)
UNION ALL SELECT 'funnel_totals' FROM s, d WHERE (s.e, s.c, s.k, s.a) IS DISTINCT FROM (d.e, d.c, d.k, d.a)
UNION ALL SELECT 'seller_rows' FROM r, t WHERE r.n <> t.n OR r.sellers <> r.n
UNION ALL SELECT 'scored_outside_population' FROM r WHERE r.scored_outside > 0 OR r.bad_p > 0
UNION ALL
SELECT 'prediction_mismatch' FROM mart.bi_seller_risk_latest b
JOIN mart.ml_predictions p ON p.seller_id = b.seller_id AND p.snapshot_date = b.snapshot_date
 AND p.model_version = b.model_version
WHERE b.ml_status = 'scored' AND b.ml_probability IS DISTINCT FROM p.probability
UNION ALL
SELECT 'shown_without_current_model' FROM mart.bi_seller_risk_latest b
LEFT JOIN mart.bi_ml_model_current m ON true
WHERE b.ml_status = 'scored' AND NOT coalesce(m.is_current_data, false)
UNION ALL
SELECT 'customer_profile_rows' FROM (SELECT (SELECT count(*) FROM mart.bi_customer_profile) a,
                                            (SELECT count(*) FROM mart.agg_customer_profile) b) x WHERE a <> b
UNION ALL
SELECT 'customer_purchase_dates' FROM mart.bi_customer_profile b
JOIN (SELECT customer_id, min(occasion_date) f, max(occasion_date) l FROM mart.fct_purchase_occasions
      GROUP BY customer_id) o USING (customer_id)
WHERE b.first_purchase_date IS DISTINCT FROM o.f OR b.last_purchase_date IS DISTINCT FROM o.l
