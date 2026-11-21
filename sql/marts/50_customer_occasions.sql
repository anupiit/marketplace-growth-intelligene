-- =============================================================================================
-- Purchase occasions (Phase 5A).
-- bridge_order_occasion  GRAIN: order (ALL orders, any status). Original order ids are preserved.
--   Orders are grouped only on reliable evidence: the same customer AND the same validated
--   attributed checkout session (fct_orders.is_attributed). Unattributed orders are always their
--   own occasion. occasion_id = smallest order_id of the group, whatever the order statuses, so
--   as-of snapshots can regroup the same orders by their status at each date.
-- fct_purchase_occasions GRAIN: occasion with >= 1 non-cancelled order (data-end view).
-- fct_purchase_intervals GRAIN: data-end occasion -> gap to the customer's next occasion
--   (right-censored at the snapshot for the last occasion).
-- =============================================================================================
DROP TABLE IF EXISTS mart.bridge_order_occasion CASCADE;
CREATE TABLE mart.bridge_order_occasion (
    order_id               BIGINT   NOT NULL,
    occasion_id            BIGINT   NOT NULL,
    customer_id            BIGINT   NOT NULL,
    attributed_session_id  BIGINT   NULL,       -- grouping evidence (NULL = ungrouped)
    orders_in_group        INTEGER  NOT NULL,   -- all statuses
    CONSTRAINT pk_bridge_order_occasion PRIMARY KEY (order_id),
    CONSTRAINT ck_boo_group CHECK (orders_in_group >= 1 AND (attributed_session_id IS NOT NULL OR orders_in_group = 1))
);

INSERT INTO mart.bridge_order_occasion (order_id, occasion_id, customer_id, attributed_session_id, orders_in_group)
SELECT o.order_id,
       CASE WHEN o.is_attributed
            THEN min(o.order_id) OVER (PARTITION BY o.customer_id, o.attributed_session_id)
            ELSE o.order_id END,
       o.customer_id,
       CASE WHEN o.is_attributed THEN o.attributed_session_id END,
       CASE WHEN o.is_attributed
            THEN count(*) OVER (PARTITION BY o.customer_id, o.attributed_session_id)::int
            ELSE 1 END
FROM mart.fct_orders o;

ALTER TABLE mart.bridge_order_occasion
    ADD CONSTRAINT fk_boo_order FOREIGN KEY (order_id) REFERENCES mart.fct_orders (order_id),
    ADD CONSTRAINT fk_boo_customer FOREIGN KEY (customer_id) REFERENCES mart.dim_customer (customer_id);
CREATE INDEX ix_boo_occasion ON mart.bridge_order_occasion (occasion_id);

-- ---------------------------------------------------------------------------------------------
DROP TABLE IF EXISTS mart.fct_purchase_occasions CASCADE;
CREATE TABLE mart.fct_purchase_occasions (
    occasion_id            BIGINT         NOT NULL,
    customer_id            BIGINT         NOT NULL,
    attributed_session_id  BIGINT         NULL,
    occasion_ts            TIMESTAMPTZ    NOT NULL,   -- earliest non-cancelled order of the occasion
    occasion_date          DATE           NOT NULL,
    occasion_month         DATE           NOT NULL,
    order_count            INTEGER        NOT NULL,   -- non-cancelled orders in the occasion
    order_ids              BIGINT[]       NOT NULL,   -- non-cancelled order ids, ascending
    merchandise            NUMERIC(16,2)  NOT NULL,   -- SUM(merchandise_net), before refunds
    nmv                    NUMERIC(16,2)  NOT NULL,   -- approved NMV (data-end)
    net_revenue            NUMERIC(22,6)  NOT NULL,   -- platform net revenue (data-end)
    occasion_seq           INTEGER        NOT NULL,   -- 1 = customer's first occasion
    CONSTRAINT pk_fct_purchase_occasions PRIMARY KEY (occasion_id),
    CONSTRAINT uq_fpo_customer_seq UNIQUE (customer_id, occasion_seq),
    CONSTRAINT ck_fpo_orders CHECK (order_count = cardinality(order_ids) AND order_count >= 1)
);

INSERT INTO mart.fct_purchase_occasions (
    occasion_id, customer_id, attributed_session_id, occasion_ts, occasion_date, occasion_month,
    order_count, order_ids, merchandise, nmv, net_revenue, occasion_seq
)
WITH g AS (
    SELECT b.occasion_id, b.customer_id, b.attributed_session_id, min(o.order_ts) AS ts,
           count(*) AS n, array_agg(o.order_id ORDER BY o.order_id) AS ids,
           sum(o.merchandise_net) AS merch, sum(o.nmv) AS nmv, sum(o.net_revenue) AS rev
    FROM mart.bridge_order_occasion b
    JOIN mart.fct_orders o ON o.order_id = b.order_id
    WHERE NOT o.is_cancelled
    GROUP BY b.occasion_id, b.customer_id, b.attributed_session_id
)
SELECT occasion_id, customer_id, attributed_session_id, ts, (ts AT TIME ZONE 'UTC')::date,
       date_trunc('month', ts AT TIME ZONE 'UTC')::date, n, ids, merch, nmv, rev,
       row_number() OVER (PARTITION BY customer_id ORDER BY ts, occasion_id)::int
FROM g;

ALTER TABLE mart.fct_purchase_occasions
    ADD CONSTRAINT fk_fpo_customer FOREIGN KEY (customer_id) REFERENCES mart.dim_customer (customer_id),
    ADD CONSTRAINT fk_fpo_date FOREIGN KEY (occasion_date) REFERENCES mart.dim_date (date_key);
CREATE INDEX ix_fpo_customer_ts ON mart.fct_purchase_occasions (customer_id, occasion_ts);

-- ---------------------------------------------------------------------------------------------
DROP TABLE IF EXISTS mart.fct_purchase_intervals CASCADE;
CREATE TABLE mart.fct_purchase_intervals (
    occasion_id        BIGINT       NOT NULL,
    customer_id        BIGINT       NOT NULL,
    occasion_seq       INTEGER      NOT NULL,
    occasion_ts        TIMESTAMPTZ  NOT NULL,
    next_occasion_ts   TIMESTAMPTZ  NULL,
    is_censored        BOOLEAN      NOT NULL,   -- no next occasion observed before the snapshot
    duration_days      NUMERIC      NOT NULL,   -- gap to next occasion, or to the snapshot if censored
    gap_days           NUMERIC      NULL,       -- observed gap only (NULL when censored)
    CONSTRAINT pk_fct_purchase_intervals PRIMARY KEY (occasion_id),
    CONSTRAINT ck_fpi_censoring CHECK (is_censored = (next_occasion_ts IS NULL)
                                   AND (gap_days IS NULL) = is_censored AND duration_days >= 0)
);

INSERT INTO mart.fct_purchase_intervals (
    occasion_id, customer_id, occasion_seq, occasion_ts, next_occasion_ts, is_censored, duration_days, gap_days
)
SELECT x.occasion_id, x.customer_id, x.occasion_seq, x.occasion_ts, x.nxt, x.nxt IS NULL,
       EXTRACT(EPOCH FROM coalesce(x.nxt, p.snapshot_ts) - x.occasion_ts) / 86400,
       EXTRACT(EPOCH FROM x.nxt - x.occasion_ts) / 86400
FROM (SELECT occasion_id, customer_id, occasion_seq, occasion_ts,
             lead(occasion_ts) OVER (PARTITION BY customer_id ORDER BY occasion_seq) AS nxt
      FROM mart.fct_purchase_occasions) x
CROSS JOIN mart.kpi_params p;

ALTER TABLE mart.fct_purchase_intervals
    ADD CONSTRAINT fk_fpi_occasion FOREIGN KEY (occasion_id) REFERENCES mart.fct_purchase_occasions (occasion_id);
CREATE INDEX ix_fpi_customer ON mart.fct_purchase_intervals (customer_id);
