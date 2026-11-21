-- =============================================================================================
-- Customer, seller and product dimensions (grain: one row per natural key).
-- =============================================================================================

-- dim_customer -------------------------------------------------------------------------------
-- Cohort = month of the first NON-CANCELLED order (KPI catalog: cohort_retention_rate,
-- repeat_purchase_rate_90d, customer_nmv_12m). Eligibility flags encode right-censoring:
-- a customer whose observation window isn't complete gets NULL outcomes, never 0.
DROP TABLE IF EXISTS mart.dim_customer CASCADE;
CREATE TABLE mart.dim_customer (
    customer_id                BIGINT         NOT NULL,
    signup_ts                  TIMESTAMPTZ    NOT NULL,
    signup_date                DATE           NOT NULL,
    signup_month               DATE           NOT NULL,
    country                    TEXT           NOT NULL,
    region                     TEXT           NOT NULL,
    city                       TEXT           NOT NULL,
    acquisition_channel        TEXT           NOT NULL,
    marketing_opt_in           BOOLEAN        NOT NULL,
    placed_order_count         INTEGER        NOT NULL,
    non_cancelled_order_count  INTEGER        NOT NULL,
    is_purchaser               BOOLEAN        NOT NULL,   -- has >= 1 non-cancelled order
    first_order_id             BIGINT         NULL,
    first_order_ts             TIMESTAMPTZ    NULL,
    first_order_date           DATE           NULL,
    cohort_month               DATE           NULL,
    first_order_promo_code     TEXT           NULL,
    first_order_line_count     INTEGER        NULL,
    first_order_seller_count   INTEGER        NULL,
    first_order_merchandise    NUMERIC(14,2)  NULL,       -- SUM(line_total) of the first order
    second_order_ts            TIMESTAMPTZ    NULL,       -- second non-cancelled order
    is_repeat_90d_eligible     BOOLEAN        NOT NULL,   -- first order <= snapshot - 90 days
    has_repeat_within_90d      BOOLEAN        NULL,       -- NULL when not eligible (right-censored)
    is_nmv_12m_eligible        BOOLEAN        NOT NULL,   -- first order <= snapshot - 12 months
    CONSTRAINT pk_dim_customer PRIMARY KEY (customer_id),
    CONSTRAINT ck_dim_customer_purchaser CHECK (is_purchaser = (first_order_id IS NOT NULL)),
    CONSTRAINT ck_dim_customer_counts CHECK (non_cancelled_order_count <= placed_order_count),
    CONSTRAINT ck_dim_customer_cohort CHECK (cohort_month IS NOT DISTINCT FROM
        date_trunc('month', first_order_ts AT TIME ZONE 'UTC')::date),
    CONSTRAINT ck_dim_customer_repeat_null CHECK ((has_repeat_within_90d IS NULL) = (NOT is_repeat_90d_eligible)),
    CONSTRAINT ck_dim_customer_second CHECK (second_order_ts IS NULL OR second_order_ts >= first_order_ts)
);

INSERT INTO mart.dim_customer (
    customer_id, signup_ts, signup_date, signup_month, country, region, city, acquisition_channel,
    marketing_opt_in, placed_order_count, non_cancelled_order_count, is_purchaser, first_order_id,
    first_order_ts, first_order_date, cohort_month, first_order_promo_code, first_order_line_count,
    first_order_seller_count, first_order_merchandise, second_order_ts, is_repeat_90d_eligible,
    has_repeat_within_90d, is_nmv_12m_eligible
)
WITH p AS (SELECT * FROM mart.kpi_params),
ranked AS (
    SELECT o.customer_id, o.order_id, o.order_ts, o.promo_code,
           row_number() OVER (PARTITION BY o.customer_id ORDER BY o.order_ts, o.order_id) AS rn
    FROM core.orders o
    WHERE o.order_status <> 'cancelled'
),
counts AS (
    SELECT customer_id, count(*) AS placed, count(*) FILTER (WHERE order_status <> 'cancelled') AS non_cancelled
    FROM core.orders GROUP BY customer_id
),
first_lines AS (
    SELECT i.order_id, count(*) AS line_count, count(DISTINCT i.seller_id) AS seller_count,
           sum(i.line_total) AS merchandise
    FROM core.order_items i
    JOIN ranked r ON r.order_id = i.order_id AND r.rn = 1
    GROUP BY i.order_id
)
SELECT
    c.customer_id, c.signup_ts, (c.signup_ts AT TIME ZONE 'UTC')::date,
    date_trunc('month', c.signup_ts AT TIME ZONE 'UTC')::date,
    c.country, c.region, c.city, c.acquisition_channel, c.marketing_opt_in,
    coalesce(n.placed, 0), coalesce(n.non_cancelled, 0), coalesce(n.non_cancelled, 0) > 0,
    f.order_id, f.order_ts, (f.order_ts AT TIME ZONE 'UTC')::date,
    date_trunc('month', f.order_ts AT TIME ZONE 'UTC')::date,
    f.promo_code, fl.line_count, fl.seller_count, fl.merchandise,
    s.order_ts,
    coalesce(f.order_ts <= p.snapshot_ts - interval '90 days', false),
    CASE WHEN f.order_ts <= p.snapshot_ts - interval '90 days'   -- 90 days: repeat_purchase_rate_90d
         THEN s.order_ts IS NOT NULL AND s.order_ts <= f.order_ts + interval '90 days' END,
    coalesce(f.order_ts <= p.snapshot_ts - interval '12 months', false)   -- customer_nmv_12m
FROM core.customers c
CROSS JOIN p
LEFT JOIN counts n ON n.customer_id = c.customer_id
LEFT JOIN ranked f ON f.customer_id = c.customer_id AND f.rn = 1
LEFT JOIN ranked s ON s.customer_id = c.customer_id AND s.rn = 2
LEFT JOIN first_lines fl ON fl.order_id = f.order_id;

-- Foreign keys added after the bulk insert: validated in one set-based pass
ALTER TABLE mart.dim_customer
    ADD CONSTRAINT fk_dim_customer_signup_date FOREIGN KEY (signup_date) REFERENCES mart.dim_date (date_key),
    ADD CONSTRAINT fk_dim_customer_first_date FOREIGN KEY (first_order_date) REFERENCES mart.dim_date (date_key);

CREATE INDEX ix_dim_customer_cohort ON mart.dim_customer (cohort_month);

-- dim_seller ---------------------------------------------------------------------------------
DROP TABLE IF EXISTS mart.dim_seller CASCADE;
CREATE TABLE mart.dim_seller (
    seller_id                  BIGINT       NOT NULL,
    seller_name                TEXT         NOT NULL,
    onboarded_ts               TIMESTAMPTZ  NOT NULL,
    onboarded_date             DATE         NOT NULL,
    country                    TEXT         NOT NULL,
    region                     TEXT         NOT NULL,
    seller_tier                TEXT         NOT NULL,
    primary_category_id        BIGINT       NOT NULL,
    primary_category_name      TEXT         NOT NULL,
    product_count              INTEGER      NOT NULL,
    active_product_count       INTEGER      NOT NULL,
    CONSTRAINT pk_dim_seller PRIMARY KEY (seller_id),
    CONSTRAINT ck_dim_seller_products CHECK (active_product_count <= product_count)
);

INSERT INTO mart.dim_seller (
    seller_id, seller_name, onboarded_ts, onboarded_date, country, region, seller_tier,
    primary_category_id, primary_category_name, product_count, active_product_count
)
SELECT s.seller_id, s.seller_name, s.onboarded_ts, (s.onboarded_ts AT TIME ZONE 'UTC')::date,
       s.country, s.region, s.seller_tier, s.primary_category_id, c.category_name,
       coalesce(pc.n, 0), coalesce(pc.n_active, 0)
FROM core.sellers s
JOIN core.categories c ON c.category_id = s.primary_category_id
LEFT JOIN (
    SELECT seller_id, count(*) AS n, count(*) FILTER (WHERE is_active) AS n_active
    FROM core.products GROUP BY seller_id
) pc ON pc.seller_id = s.seller_id;

-- Foreign keys added after the bulk insert: validated in one set-based pass
ALTER TABLE mart.dim_seller
    ADD CONSTRAINT fk_dim_seller_onboarded FOREIGN KEY (onboarded_date) REFERENCES mart.dim_date (date_key);

-- dim_product --------------------------------------------------------------------------------
-- Category hierarchy flattened to (leaf, top-level). commission_rate is the category's current rate.
-- The core model keeps no rate history, so fct_order_items snapshots the same value.
DROP TABLE IF EXISTS mart.dim_product CASCADE;
CREATE TABLE mart.dim_product (
    product_id             BIGINT         NOT NULL,
    seller_id              BIGINT         NOT NULL,
    product_name           TEXT           NOT NULL,
    brand                  TEXT           NOT NULL,
    category_id            BIGINT         NOT NULL,   -- leaf
    category_name          TEXT           NOT NULL,
    top_category_id        BIGINT         NOT NULL,
    top_category_name      TEXT           NOT NULL,
    commission_rate        NUMERIC(5,4)   NOT NULL,
    list_price             NUMERIC(12,2)  NOT NULL,
    unit_cost              NUMERIC(12,2)  NOT NULL,
    weight_g               INTEGER        NOT NULL,
    created_ts             TIMESTAMPTZ    NOT NULL,
    created_date           DATE           NOT NULL,
    is_active              BOOLEAN        NOT NULL,
    CONSTRAINT pk_dim_product PRIMARY KEY (product_id)
);

INSERT INTO mart.dim_product (
    product_id, seller_id, product_name, brand, category_id, category_name, top_category_id,
    top_category_name, commission_rate, list_price, unit_cost, weight_g, created_ts, created_date, is_active
)
SELECT p.product_id, p.seller_id, p.product_name, p.brand,
       leaf.category_id, leaf.category_name,
       coalesce(top.category_id, leaf.category_id), coalesce(top.category_name, leaf.category_name),
       leaf.commission_rate, p.list_price, p.unit_cost, p.weight_g, p.created_ts,
       (p.created_ts AT TIME ZONE 'UTC')::date, p.is_active
FROM core.products p
JOIN core.categories leaf ON leaf.category_id = p.category_id
LEFT JOIN core.categories top ON top.category_id = leaf.parent_category_id;

-- Foreign keys added after the bulk insert: validated in one set-based pass
ALTER TABLE mart.dim_product
    ADD CONSTRAINT fk_dim_product_seller FOREIGN KEY (seller_id) REFERENCES mart.dim_seller (seller_id),
    ADD CONSTRAINT fk_dim_product_created FOREIGN KEY (created_date) REFERENCES mart.dim_date (date_key);

CREATE INDEX ix_dim_product_seller ON mart.dim_product (seller_id);
CREATE INDEX ix_dim_product_top_category ON mart.dim_product (top_category_id);
