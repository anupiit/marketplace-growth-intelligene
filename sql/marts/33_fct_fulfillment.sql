-- =============================================================================================
-- fct_shipments  GRAIN: one row per shipment (= one per order x seller).
-- fct_returns    GRAIN: one row per return record.
-- fct_reviews    GRAIN: one row per review (verified and unverified).
-- Each joins only to its parent at a many-to-one grain, so there is no fanout.
-- =============================================================================================
DROP TABLE IF EXISTS mart.fct_shipments CASCADE;
CREATE TABLE mart.fct_shipments (
    shipment_id             BIGINT         NOT NULL,
    order_id                BIGINT         NOT NULL,
    seller_id               BIGINT         NOT NULL,
    customer_id             BIGINT         NOT NULL,
    order_ts                TIMESTAMPTZ    NOT NULL,
    order_date              DATE           NOT NULL,
    carrier                 TEXT           NOT NULL,
    shipping_method         TEXT           NOT NULL,
    shipment_status         TEXT           NOT NULL,
    shipped_ts              TIMESTAMPTZ    NULL,
    promised_delivery_date  DATE           NOT NULL,   -- KPI period for on_time_delivery_rate
    promised_month          DATE           NOT NULL,
    delivered_ts            TIMESTAMPTZ    NULL,
    delivered_date          DATE           NULL,       -- KPI period for avg_delivery_days (UTC)
    delivered_month         DATE           NULL,
    is_delivered            BOOLEAN        NOT NULL,
    is_due                  BOOLEAN        NOT NULL,   -- delivered, or promised date passed by the snapshot
    is_on_time              BOOLEAN        NOT NULL,   -- delivered on/before the promised UTC date
    is_late                 BOOLEAN        NOT NULL,   -- due and not on time (includes lost/stuck)
    late_days               INTEGER        NULL,       -- days past promise for due-and-late shipments
    handling_hours          NUMERIC        NULL,
    delivery_days           NUMERIC        NULL,       -- (delivered_ts - order_ts) in days
    CONSTRAINT pk_fct_shipments PRIMARY KEY (shipment_id),
    CONSTRAINT uq_fct_shipments_order_seller UNIQUE (order_id, seller_id),
    CONSTRAINT ck_fsh_on_time CHECK (NOT is_on_time OR (is_delivered AND is_due)),
    CONSTRAINT ck_fsh_late CHECK (is_late = (is_due AND NOT is_on_time)),
    CONSTRAINT ck_fsh_delivered CHECK (is_delivered = (delivered_ts IS NOT NULL)),
    CONSTRAINT ck_fsh_delivery_days CHECK (delivery_days IS NULL OR delivery_days >= 0)
);

INSERT INTO mart.fct_shipments (
    shipment_id, order_id, seller_id, customer_id, order_ts, order_date, carrier, shipping_method,
    shipment_status, shipped_ts, promised_delivery_date, promised_month, delivered_ts, delivered_date,
    delivered_month, is_delivered, is_due, is_on_time, is_late, late_days, handling_hours, delivery_days
)
WITH p AS (SELECT * FROM mart.kpi_params),
s AS (
    SELECT sh.*, o.customer_id, o.order_ts,
           (sh.delivered_ts AT TIME ZONE 'UTC')::date AS d_date,
           sh.delivered_ts IS NOT NULL AS delivered,
           (sh.delivered_ts IS NOT NULL OR sh.promised_delivery_date < p.snapshot_date) AS due,
           p.snapshot_date
    FROM core.shipments sh
    JOIN core.orders o ON o.order_id = sh.order_id
    CROSS JOIN p
)
SELECT
    s.shipment_id, s.order_id, s.seller_id, s.customer_id, s.order_ts, (s.order_ts AT TIME ZONE 'UTC')::date,
    s.carrier, s.shipping_method, s.shipment_status, s.shipped_ts, s.promised_delivery_date,
    date_trunc('month', s.promised_delivery_date)::date, s.delivered_ts, s.d_date,
    date_trunc('month', s.d_date)::date, s.delivered, s.due,
    s.delivered AND s.d_date <= s.promised_delivery_date,
    s.due AND NOT (s.delivered AND s.d_date <= s.promised_delivery_date),
    CASE WHEN s.due AND NOT (s.delivered AND s.d_date <= s.promised_delivery_date)
         THEN coalesce(s.d_date, s.snapshot_date) - s.promised_delivery_date END,
    EXTRACT(EPOCH FROM s.shipped_ts - s.order_ts) / 3600,
    EXTRACT(EPOCH FROM s.delivered_ts - s.order_ts) / 86400
FROM s;

-- Foreign keys added after the bulk insert: validated in one set-based pass
ALTER TABLE mart.fct_shipments
    ADD CONSTRAINT fk_fsh_order FOREIGN KEY (order_id) REFERENCES mart.fct_orders (order_id),
    ADD CONSTRAINT fk_fsh_seller FOREIGN KEY (seller_id) REFERENCES mart.dim_seller (seller_id),
    ADD CONSTRAINT fk_fsh_customer FOREIGN KEY (customer_id) REFERENCES mart.dim_customer (customer_id),
    ADD CONSTRAINT fk_fsh_promised FOREIGN KEY (promised_delivery_date) REFERENCES mart.dim_date (date_key),
    ADD CONSTRAINT fk_fsh_delivered FOREIGN KEY (delivered_date) REFERENCES mart.dim_date (date_key);

CREATE INDEX ix_fsh_seller_promised ON mart.fct_shipments (seller_id, promised_delivery_date);
CREATE INDEX ix_fsh_delivered_date ON mart.fct_shipments (delivered_date);

-- ---------------------------------------------------------------------------------------------
DROP TABLE IF EXISTS mart.fct_returns CASCADE;
CREATE TABLE mart.fct_returns (
    return_id          BIGINT         NOT NULL,
    order_item_id      BIGINT         NOT NULL,
    order_id           BIGINT         NOT NULL,
    seller_id          BIGINT         NOT NULL,
    product_id         BIGINT         NOT NULL,
    customer_id        BIGINT         NOT NULL,
    requested_ts       TIMESTAMPTZ    NOT NULL,
    requested_date     DATE           NOT NULL,
    return_reason      TEXT           NOT NULL,
    return_status      TEXT           NOT NULL,
    is_rejected        BOOLEAN        NOT NULL,
    is_completed       BOOLEAN        NOT NULL,   -- status in completed_return_statuses
    is_seller_fault    BOOLEAN        NOT NULL,   -- reason in seller_fault_return_reasons
    refund_amount      NUMERIC(12,2)  NULL,
    received_ts        TIMESTAMPTZ    NULL,
    delivered_ts       TIMESTAMPTZ    NOT NULL,
    days_to_return     NUMERIC        NOT NULL,   -- requested_ts - delivered_ts, in days
    -- Phase 5B lifecycle (core-2.1.0). lifecycle_version 1 = legacy row: decision/refund times
    -- unknown (NULL). Historical seller risk reads these via sql/marts/41 (no final-status shortcut).
    approved_ts        TIMESTAMPTZ    NULL,
    rejected_ts        TIMESTAMPTZ    NULL,
    refunded_ts        TIMESTAMPTZ    NULL,
    lifecycle_version  SMALLINT       NOT NULL,
    CONSTRAINT pk_fct_returns PRIMARY KEY (return_id),
    CONSTRAINT ck_fr_refund CHECK ((refund_amount IS NOT NULL) = is_completed),
    CONSTRAINT ck_fr_days CHECK (days_to_return >= 0)
);

INSERT INTO mart.fct_returns (
    return_id, order_item_id, order_id, seller_id, product_id, customer_id, requested_ts, requested_date,
    return_reason, return_status, is_rejected, is_completed, is_seller_fault, refund_amount, received_ts,
    delivered_ts, days_to_return, approved_ts, rejected_ts, refunded_ts, lifecycle_version
)
SELECT r.return_id, r.order_item_id, i.order_id, i.seller_id, i.product_id, i.customer_id,
       r.requested_ts, (r.requested_ts AT TIME ZONE 'UTC')::date, r.return_reason, r.return_status,
       r.return_status = 'rejected', r.return_status = ANY (p.completed_return_statuses),
       r.return_reason = ANY (p.seller_fault_return_reasons), r.refund_amount, r.received_ts,
       i.delivered_ts, EXTRACT(EPOCH FROM r.requested_ts - i.delivered_ts) / 86400,
       r.approved_ts, r.rejected_ts, r.refunded_ts, r.lifecycle_version
FROM core.returns r
JOIN mart.fct_order_items i ON i.order_item_id = r.order_item_id
CROSS JOIN mart.kpi_params p;

-- Foreign keys added after the bulk insert: validated in one set-based pass
ALTER TABLE mart.fct_returns
    ADD CONSTRAINT fk_fr_item FOREIGN KEY (order_item_id) REFERENCES mart.fct_order_items (order_item_id),
    ADD CONSTRAINT fk_fr_order FOREIGN KEY (order_id) REFERENCES mart.fct_orders (order_id),
    ADD CONSTRAINT fk_fr_seller FOREIGN KEY (seller_id) REFERENCES mart.dim_seller (seller_id),
    ADD CONSTRAINT fk_fr_product FOREIGN KEY (product_id) REFERENCES mart.dim_product (product_id),
    ADD CONSTRAINT fk_fr_customer FOREIGN KEY (customer_id) REFERENCES mart.dim_customer (customer_id),
    ADD CONSTRAINT fk_fr_date FOREIGN KEY (requested_date) REFERENCES mart.dim_date (date_key);

CREATE INDEX ix_fr_item ON mart.fct_returns (order_item_id);

-- ---------------------------------------------------------------------------------------------
DROP TABLE IF EXISTS mart.fct_reviews CASCADE;
CREATE TABLE mart.fct_reviews (
    review_id            BIGINT         NOT NULL,
    order_item_id        BIGINT         NULL,      -- NULL = unverified
    customer_id          BIGINT         NOT NULL,
    seller_id            BIGINT         NOT NULL,
    product_id           BIGINT         NOT NULL,
    rating               SMALLINT       NOT NULL,
    has_text             BOOLEAN        NOT NULL,
    review_ts            TIMESTAMPTZ    NOT NULL,
    review_date          DATE           NOT NULL,
    review_month         DATE           NOT NULL,
    verified_purchase    BOOLEAN        NOT NULL,
    is_negative          BOOLEAN        NOT NULL,  -- verified and rating <= negative_review_max_rating
    days_after_delivery  NUMERIC        NULL,      -- verified only
    CONSTRAINT pk_fct_reviews PRIMARY KEY (review_id),
    CONSTRAINT ck_frv_verified CHECK (verified_purchase = (order_item_id IS NOT NULL)),
    CONSTRAINT ck_frv_negative CHECK (NOT is_negative OR verified_purchase)
);

INSERT INTO mart.fct_reviews (
    review_id, order_item_id, customer_id, seller_id, product_id, rating, has_text, review_ts,
    review_date, review_month, verified_purchase, is_negative, days_after_delivery
)
SELECT v.review_id, v.order_item_id, v.customer_id, v.seller_id, v.product_id, v.rating,
       v.review_text IS NOT NULL, v.review_ts, (v.review_ts AT TIME ZONE 'UTC')::date,
       date_trunc('month', v.review_ts AT TIME ZONE 'UTC')::date, v.verified_purchase,
       v.verified_purchase AND v.rating <= p.negative_review_max_rating,
       EXTRACT(EPOCH FROM v.review_ts - i.delivered_ts) / 86400
FROM core.reviews v
CROSS JOIN mart.kpi_params p
LEFT JOIN mart.fct_order_items i ON i.order_item_id = v.order_item_id;

-- Foreign keys added after the bulk insert: validated in one set-based pass
ALTER TABLE mart.fct_reviews
    ADD CONSTRAINT fk_frv_item FOREIGN KEY (order_item_id) REFERENCES mart.fct_order_items (order_item_id),
    ADD CONSTRAINT fk_frv_customer FOREIGN KEY (customer_id) REFERENCES mart.dim_customer (customer_id),
    ADD CONSTRAINT fk_frv_seller FOREIGN KEY (seller_id) REFERENCES mart.dim_seller (seller_id),
    ADD CONSTRAINT fk_frv_product FOREIGN KEY (product_id) REFERENCES mart.dim_product (product_id),
    ADD CONSTRAINT fk_frv_date FOREIGN KEY (review_date) REFERENCES mart.dim_date (date_key);

CREATE INDEX ix_frv_seller_month ON mart.fct_reviews (seller_id, review_month);
CREATE INDEX ix_frv_item ON mart.fct_reviews (order_item_id) WHERE order_item_id IS NOT NULL;
