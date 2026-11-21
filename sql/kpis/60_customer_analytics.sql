-- Customer analytics views (Phase 5A). Every ratio is pooled from counts. Nothing averages rates.

-- Segment mix per as-of date (point-in-time)
CREATE OR REPLACE VIEW mart.v_customer_segment_summary AS
SELECT a.asof_date, a.segment, count(*) AS customers,
       count(*)::numeric / sum(count(*)) OVER (PARTITION BY a.asof_date) AS share_of_buyers,
       sum(a.merchandise_value) AS merchandise_value,
       sum(a.merchandise_value) / sum(sum(a.merchandise_value)) OVER (PARTITION BY a.asof_date) AS share_of_value,
       avg(a.recency_days::numeric) AS avg_recency_days, avg(a.frequency::numeric) AS avg_frequency
FROM mart.agg_customer_asof a
GROUP BY a.asof_date, a.segment;

-- Customer states per as-of date, including registered customers with no purchase yet.
-- observed_churn_rate = churned / (active + churned); immature buyers are excluded (right-censored).
CREATE OR REPLACE VIEW mart.v_customer_state_summary AS
WITH s AS (
    SELECT asof_date, count(*) FILTER (WHERE churn_state = 'immature') AS immature,
           count(*) FILTER (WHERE churn_state = 'active') AS active,
           count(*) FILTER (WHERE churn_state = 'observed_churned') AS churned
    FROM mart.agg_customer_asof GROUP BY asof_date
),
reg AS (
    SELECT s.asof_date, count(c.customer_id) AS registered
    FROM s JOIN mart.dim_customer c ON c.signup_ts < (s.asof_date::timestamp AT TIME ZONE 'UTC')
    GROUP BY s.asof_date
)
SELECT s.asof_date, reg.registered, reg.registered - (s.immature + s.active + s.churned) AS never_purchased,
       s.immature, s.active, s.churned,
       CASE WHEN s.active + s.churned > 0 THEN s.churned::numeric / (s.active + s.churned) END AS observed_churn_rate
FROM s JOIN reg USING (asof_date);

-- Forward outcomes per as-of date (mature windows only)
CREATE OR REPLACE VIEW mart.v_customer_churn_outcomes AS
SELECT asof_date,
       count(*) FILTER (WHERE churned_within_h IS NOT NULL) AS at_risk_population,
       count(*) FILTER (WHERE churned_within_h) AS churned,
       CASE WHEN count(*) FILTER (WHERE churned_within_h IS NOT NULL) > 0
            THEN (count(*) FILTER (WHERE churned_within_h))::numeric
                 / count(*) FILTER (WHERE churned_within_h IS NOT NULL) END AS forward_churn_rate,
       count(*) FILTER (WHERE reactivated_within_h IS NOT NULL) AS churned_population,
       count(*) FILTER (WHERE reactivated_within_h) AS reactivated,
       CASE WHEN count(*) FILTER (WHERE reactivated_within_h IS NOT NULL) > 0
            THEN (count(*) FILTER (WHERE reactivated_within_h))::numeric
                 / count(*) FILTER (WHERE reactivated_within_h IS NOT NULL) END AS reactivation_rate
FROM mart.customer_churn_labels
WHERE is_label_mature
GROUP BY asof_date;

-- Value contribution by data-end NMV decile (1 = top). Ties share a decile (rank-based).
CREATE OR REPLACE VIEW mart.v_customer_value_contribution AS
WITH r AS (
    SELECT customer_id, nmv_total, net_revenue_total,
           1 + (10 * (rank() OVER (ORDER BY nmv_total DESC) - 1)) / count(*) OVER () AS decile
    FROM mart.agg_customer_profile
)
SELECT decile, count(*) AS customers, sum(nmv_total) AS nmv, sum(net_revenue_total) AS net_revenue,
       sum(nmv_total) / sum(sum(nmv_total)) OVER () AS nmv_share,
       sum(sum(nmv_total)) OVER (ORDER BY decile) / sum(sum(nmv_total)) OVER () AS cumulative_nmv_share,
       sum(net_revenue_total) / sum(sum(net_revenue_total)) OVER () AS net_revenue_share
FROM r GROUP BY decile;

-- Value by segment at the data-end snapshot (NMV and net revenue kept separate)
CREATE OR REPLACE VIEW mart.v_customer_value_by_segment AS
SELECT segment_at_snapshot AS segment, count(*) AS customers, sum(nmv_total) AS nmv,
       sum(net_revenue_total) AS net_revenue, sum(merchandise_total) AS merchandise,
       sum(nmv_total) / sum(sum(nmv_total)) OVER () AS nmv_share,
       sum(repeat_nmv) / NULLIF(sum(nmv_total), 0) AS repeat_nmv_share,
       sum(merchandise_total) / sum(orders) AS aov_merchandise
FROM mart.agg_customer_profile GROUP BY segment_at_snapshot;

-- Conditional repeat by occasion rank: P(next occasion within 90 days | occasion k), eligible only if
-- occasion k is >= 90 days before the snapshot (right-censoring). Rank 10 means 10 or more.
CREATE OR REPLACE VIEW mart.v_repeat_by_occasion_rank AS
SELECT least(i.occasion_seq, 10) AS occasion_rank,
       count(*) AS eligible_occasions,
       count(*) FILTER (WHERE i.next_occasion_ts <= i.occasion_ts + interval '90 days') AS repeated_within_90d,
       (count(*) FILTER (WHERE i.next_occasion_ts <= i.occasion_ts + interval '90 days'))::numeric / count(*) AS repeat_rate_90d
FROM mart.fct_purchase_intervals i CROSS JOIN mart.kpi_params p
WHERE i.occasion_ts <= p.snapshot_ts - interval '90 days'
GROUP BY least(i.occasion_seq, 10);

-- Category affinity (data-end): share of customers whose primary category it is, vs NMV share
CREATE OR REPLACE VIEW mart.v_customer_category_affinity AS
WITH prim AS (SELECT primary_category_id, count(*) AS customers FROM mart.agg_customer_profile GROUP BY 1),
plat AS (
    SELECT dp.top_category_id, sum(i.line_total) AS merch
    FROM mart.fct_order_items i JOIN mart.dim_product dp USING (product_id)
    WHERE NOT i.is_cancelled_order GROUP BY 1
)
SELECT c.category_id, c.category_name, coalesce(prim.customers, 0) AS primary_customers,
       coalesce(prim.customers, 0)::numeric / sum(coalesce(prim.customers, 0)) OVER () AS primary_customer_share,
       plat.merch / sum(plat.merch) OVER () AS merchandise_share
FROM plat JOIN core.categories c ON c.category_id = plat.top_category_id
LEFT JOIN prim ON prim.primary_category_id = plat.top_category_id;

-- Current RFM (as of the data-end snapshot) with separate value measures
CREATE OR REPLACE VIEW mart.v_customer_rfm_current AS
SELECT a.customer_id, a.recency_days, a.frequency, a.merchandise_value, a.r_score, a.f_score, a.m_score,
       a.segment, a.churn_state, p.nmv_total, p.net_revenue_total
FROM mart.agg_customer_asof a
JOIN mart.kpi_params k ON a.asof_date = k.snapshot_date
JOIN mart.agg_customer_profile p ON p.customer_id = a.customer_id;
