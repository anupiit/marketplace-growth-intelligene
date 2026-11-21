-- =============================================================================================
-- customer_churn_labels. GRAIN: customer x as-of date T (same rows as agg_customer_asof).
-- FORWARD-LOOKING OUTCOMES ONLY, kept apart from the as-of features so they can't be joined into
-- features by accident. No model is trained here (Phase 5A builds labels only).
--
-- An outcome window is [T, T + H). An order counts as an occasion in it if it was placed in the window
-- and not cancelled before T + H (status as known at the end of the window).
--   churned_within_h     : for buyers active/immature at T -> no occasion in the window
--   reactivated_within_h : for buyers observed_churned at T -> >= 1 occasion in the window
-- Both are NULL when the window isn't fully observed (T + H > snapshot) or don't apply to the state.
-- Observed churn is reversible: a churned customer may reactivate.
-- =============================================================================================
DROP TABLE IF EXISTS mart.customer_churn_labels CASCADE;
CREATE TABLE mart.customer_churn_labels (
    asof_date              DATE         NOT NULL,
    customer_id            BIGINT       NOT NULL,
    churn_state            TEXT         NOT NULL,
    window_end_ts          TIMESTAMPTZ  NOT NULL,
    is_label_mature        BOOLEAN      NOT NULL,
    next_occasion_ts       TIMESTAMPTZ  NULL,      -- first qualifying order in [T, T + H)
    churned_within_h       BOOLEAN      NULL,
    reactivated_within_h   BOOLEAN      NULL,
    CONSTRAINT pk_customer_churn_labels PRIMARY KEY (asof_date, customer_id),
    CONSTRAINT ck_ccl_immature_null CHECK (is_label_mature OR (churned_within_h IS NULL AND reactivated_within_h IS NULL)),
    CONSTRAINT ck_ccl_by_state CHECK (
        (churn_state = 'observed_churned' AND churned_within_h IS NULL)
        OR (churn_state <> 'observed_churned' AND reactivated_within_h IS NULL)),
    CONSTRAINT ck_ccl_mature_defined CHECK (NOT is_label_mature OR
        (churned_within_h IS NOT NULL) <> (reactivated_within_h IS NOT NULL))
);

INSERT INTO mart.customer_churn_labels (
    asof_date, customer_id, churn_state, window_end_ts, is_label_mature, next_occasion_ts,
    churned_within_h, reactivated_within_h
)
WITH p AS (SELECT * FROM mart.kpi_params),
cp AS (SELECT * FROM mart.customer_params),
a AS (
    SELECT a.asof_date, a.customer_id, a.churn_state,
           (a.asof_date::timestamp AT TIME ZONE 'UTC') AS t0,
           (a.asof_date::timestamp AT TIME ZONE 'UTC') + make_interval(days => cp.inactivity_horizon_days) AS t1
    FROM mart.agg_customer_asof a CROSS JOIN cp
),
nxt AS (
    SELECT a.asof_date, a.customer_id, min(o.order_ts) AS next_ts
    FROM a JOIN mart.fct_orders o
      ON o.customer_id = a.customer_id AND o.order_ts >= a.t0 AND o.order_ts < a.t1
     AND (o.cancelled_ts IS NULL OR o.cancelled_ts >= a.t1)
    GROUP BY a.asof_date, a.customer_id
)
SELECT a.asof_date, a.customer_id, a.churn_state, a.t1, a.t1 <= p.snapshot_ts, n.next_ts,
       CASE WHEN a.t1 <= p.snapshot_ts AND a.churn_state <> 'observed_churned' THEN n.next_ts IS NULL END,
       CASE WHEN a.t1 <= p.snapshot_ts AND a.churn_state = 'observed_churned' THEN n.next_ts IS NOT NULL END
FROM a CROSS JOIN p
LEFT JOIN nxt n ON n.asof_date = a.asof_date AND n.customer_id = a.customer_id;

ALTER TABLE mart.customer_churn_labels
    ADD CONSTRAINT fk_ccl_asof FOREIGN KEY (asof_date, customer_id)
        REFERENCES mart.agg_customer_asof (asof_date, customer_id);
