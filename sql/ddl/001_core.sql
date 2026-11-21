-- =============================================================================================
-- core schema: normalized, constraint-enforced source of truth (schema contract 2.0.0)
--
-- Conventions
--   * BIGINT identifiers, NUMERIC(12,2) money, TIMESTAMPTZ (UTC) timestamps.
--   * Enumerations are TEXT + CHECK (ARCHITECTURE.md §4.2). Values mirror config/kpi_definitions.yaml
--     (order/return statuses, reasons) and the generator contract (mgip.generation.schema).
--   * Deletion behavior:
--       - ON DELETE CASCADE only for parts that are owned by their parent and meaningless without it
--         (order -> order_items/payments/shipments, order_item -> returns).
--       - ON DELETE SET NULL for sessions.customer_id (erasing a customer anonymizes their traffic).
--       - ON DELETE RESTRICT everywhere else (master data and customer-authored reviews are never
--         silently removed). Data is replaced via TRUNCATE + COPY in one transaction, not deletes.
--   * Idempotent: safe to run repeatedly (IF NOT EXISTS).
-- =============================================================================================

CREATE TABLE IF NOT EXISTS core.categories (
    category_id         BIGINT        NOT NULL,
    category_name       TEXT          NOT NULL,
    parent_category_id  BIGINT        NULL,
    commission_rate     NUMERIC(5,4)  NOT NULL,
    CONSTRAINT pk_categories PRIMARY KEY (category_id),
    CONSTRAINT uq_categories_name UNIQUE (category_name),
    CONSTRAINT fk_categories_parent FOREIGN KEY (parent_category_id)
        REFERENCES core.categories (category_id) ON DELETE RESTRICT,
    CONSTRAINT ck_categories_not_own_parent CHECK (parent_category_id IS NULL OR parent_category_id <> category_id),
    CONSTRAINT ck_categories_commission CHECK (commission_rate > 0 AND commission_rate < 1)
);

CREATE TABLE IF NOT EXISTS core.customers (
    customer_id          BIGINT       NOT NULL,
    signup_ts            TIMESTAMPTZ  NOT NULL,
    country              TEXT         NOT NULL,
    region               TEXT         NOT NULL,
    city                 TEXT         NOT NULL,
    acquisition_channel  TEXT         NOT NULL,
    marketing_opt_in     BOOLEAN      NOT NULL,
    CONSTRAINT pk_customers PRIMARY KEY (customer_id),
    CONSTRAINT ck_customers_country CHECK (country ~ '^[A-Z]{2}$'),
    CONSTRAINT ck_customers_region CHECK (region IN ('northeast', 'midwest', 'south', 'west')),
    CONSTRAINT ck_customers_city CHECK (length(city) > 0),
    CONSTRAINT ck_customers_channel CHECK (acquisition_channel IN
        ('organic_search', 'paid_search', 'social', 'email', 'referral', 'direct'))
);

CREATE TABLE IF NOT EXISTS core.sellers (
    seller_id            BIGINT       NOT NULL,
    seller_name          TEXT         NOT NULL,
    onboarded_ts         TIMESTAMPTZ  NOT NULL,
    country              TEXT         NOT NULL,
    region               TEXT         NOT NULL,
    seller_tier          TEXT         NOT NULL,
    primary_category_id  BIGINT       NOT NULL,
    CONSTRAINT pk_sellers PRIMARY KEY (seller_id),
    CONSTRAINT fk_sellers_primary_category FOREIGN KEY (primary_category_id)
        REFERENCES core.categories (category_id) ON DELETE RESTRICT,
    CONSTRAINT ck_sellers_country CHECK (country ~ '^[A-Z]{2}$'),
    CONSTRAINT ck_sellers_region CHECK (region IN ('northeast', 'midwest', 'south', 'west')),
    CONSTRAINT ck_sellers_tier CHECK (seller_tier IN ('bronze', 'silver', 'gold')),
    CONSTRAINT ck_sellers_name CHECK (length(seller_name) > 0)
);
CREATE INDEX IF NOT EXISTS ix_sellers_primary_category ON core.sellers (primary_category_id);

CREATE TABLE IF NOT EXISTS core.products (
    product_id    BIGINT         NOT NULL,
    seller_id     BIGINT         NOT NULL,
    category_id   BIGINT         NOT NULL,
    product_name  TEXT           NOT NULL,
    brand         TEXT           NOT NULL,
    list_price    NUMERIC(12,2)  NOT NULL,
    unit_cost     NUMERIC(12,2)  NOT NULL,
    weight_g      INTEGER        NOT NULL,
    created_ts    TIMESTAMPTZ    NOT NULL,
    is_active     BOOLEAN        NOT NULL,
    CONSTRAINT pk_products PRIMARY KEY (product_id),
    -- Target of composite FKs: a (product, seller) pair must be real (order_items, reviews)
    CONSTRAINT uq_products_product_seller UNIQUE (product_id, seller_id),
    CONSTRAINT fk_products_seller FOREIGN KEY (seller_id)
        REFERENCES core.sellers (seller_id) ON DELETE RESTRICT,
    CONSTRAINT fk_products_category FOREIGN KEY (category_id)
        REFERENCES core.categories (category_id) ON DELETE RESTRICT,
    CONSTRAINT ck_products_price CHECK (list_price > 0),
    CONSTRAINT ck_products_cost CHECK (unit_cost > 0 AND unit_cost <= list_price),
    CONSTRAINT ck_products_weight CHECK (weight_g > 0)
);
CREATE INDEX IF NOT EXISTS ix_products_seller ON core.products (seller_id);
CREATE INDEX IF NOT EXISTS ix_products_category ON core.products (category_id);

CREATE TABLE IF NOT EXISTS core.sessions (
    session_id         BIGINT       NOT NULL,
    customer_id        BIGINT       NULL,      -- NULL = anonymous session
    session_start_ts   TIMESTAMPTZ  NOT NULL,
    session_end_ts     TIMESTAMPTZ  NULL,      -- NULL = tracking gap (attribution falls back to start)
    channel            TEXT         NOT NULL,
    device_type        TEXT         NOT NULL,
    landing_page_type  TEXT         NOT NULL,
    pages_viewed       SMALLINT     NOT NULL,
    added_to_cart      BOOLEAN      NOT NULL,
    is_bounce          BOOLEAN      NOT NULL,
    is_bot_traffic     BOOLEAN      NOT NULL,
    CONSTRAINT pk_sessions PRIMARY KEY (session_id),
    CONSTRAINT fk_sessions_customer FOREIGN KEY (customer_id)
        REFERENCES core.customers (customer_id) ON DELETE SET NULL,
    CONSTRAINT ck_sessions_end_after_start CHECK (session_end_ts IS NULL OR session_end_ts >= session_start_ts),
    CONSTRAINT ck_sessions_channel CHECK (channel IN
        ('organic_search', 'paid_search', 'social', 'email', 'referral', 'direct')),
    CONSTRAINT ck_sessions_device CHECK (device_type IN ('mobile', 'desktop', 'tablet')),
    CONSTRAINT ck_sessions_landing CHECK (landing_page_type IN ('home', 'category', 'product', 'search', 'promo')),
    CONSTRAINT ck_sessions_pages CHECK (pages_viewed >= 1),
    CONSTRAINT ck_sessions_bounce_single_page CHECK (is_bounce = (pages_viewed = 1))
);
CREATE INDEX IF NOT EXISTS ix_sessions_customer ON core.sessions (customer_id) WHERE customer_id IS NOT NULL;
CREATE INDEX IF NOT EXISTS ix_sessions_start ON core.sessions (session_start_ts);

CREATE TABLE IF NOT EXISTS core.orders (
    order_id             BIGINT         NOT NULL,
    customer_id          BIGINT         NOT NULL,
    session_id           BIGINT         NULL,   -- checkout session; NULL = no session link (unattributed)
    order_ts             TIMESTAMPTZ    NOT NULL,
    order_status         TEXT           NOT NULL,
    currency             CHAR(3)        NOT NULL,
    items_subtotal       NUMERIC(12,2)  NOT NULL,
    discount_amount      NUMERIC(12,2)  NOT NULL,
    shipping_fee         NUMERIC(12,2)  NOT NULL,
    tax_amount           NUMERIC(12,2)  NOT NULL,
    total_amount         NUMERIC(12,2)  NOT NULL,
    promo_code           TEXT           NULL,
    cancelled_ts         TIMESTAMPTZ    NULL,
    cancellation_reason  TEXT           NULL,
    CONSTRAINT pk_orders PRIMARY KEY (order_id),
    CONSTRAINT fk_orders_customer FOREIGN KEY (customer_id)
        REFERENCES core.customers (customer_id) ON DELETE RESTRICT,
    CONSTRAINT fk_orders_session FOREIGN KEY (session_id)
        REFERENCES core.sessions (session_id) ON DELETE RESTRICT,
    CONSTRAINT ck_orders_status CHECK (order_status IN
        ('pending_payment', 'processing', 'shipped', 'delivered', 'cancelled')),
    CONSTRAINT ck_orders_currency CHECK (currency ~ '^[A-Z]{3}$'),
    CONSTRAINT ck_orders_money_non_negative CHECK (items_subtotal >= 0 AND discount_amount >= 0
        AND shipping_fee >= 0 AND tax_amount >= 0 AND total_amount >= 0),
    CONSTRAINT ck_orders_discount_le_subtotal CHECK (discount_amount <= items_subtotal),
    CONSTRAINT ck_orders_total CHECK (total_amount = items_subtotal - discount_amount + shipping_fee + tax_amount),
    CONSTRAINT ck_orders_promo_code CHECK (promo_code IS NULL OR promo_code IN ('WELCOME10', 'SAVE5', 'SAVE10', 'HOLIDAY15')),
    CONSTRAINT ck_orders_cancel_ts CHECK ((order_status = 'cancelled') = (cancelled_ts IS NOT NULL)),
    CONSTRAINT ck_orders_cancel_reason CHECK ((order_status = 'cancelled') = (cancellation_reason IS NOT NULL)),
    CONSTRAINT ck_orders_cancel_reason_value CHECK (cancellation_reason IS NULL OR cancellation_reason IN
        ('customer_changed_mind', 'payment_failed', 'out_of_stock', 'delivery_too_slow', 'other')),
    CONSTRAINT ck_orders_cancel_after_order CHECK (cancelled_ts IS NULL OR cancelled_ts >= order_ts)
);
CREATE INDEX IF NOT EXISTS ix_orders_customer ON core.orders (customer_id);
CREATE INDEX IF NOT EXISTS ix_orders_session ON core.orders (session_id) WHERE session_id IS NOT NULL;
CREATE INDEX IF NOT EXISTS ix_orders_order_ts ON core.orders (order_ts);

-- One row per (order, product). seller_id is on the line (not the order): an order can span sellers.
CREATE TABLE IF NOT EXISTS core.order_items (
    order_item_id       BIGINT         NOT NULL,
    order_id            BIGINT         NOT NULL,
    product_id          BIGINT         NOT NULL,
    seller_id           BIGINT         NOT NULL,
    quantity            SMALLINT       NOT NULL,
    unit_price          NUMERIC(12,2)  NOT NULL,
    unit_cost_snapshot  NUMERIC(12,2)  NOT NULL,
    discount_amount     NUMERIC(12,2)  NOT NULL,
    line_total          NUMERIC(12,2)  NOT NULL,
    CONSTRAINT pk_order_items PRIMARY KEY (order_item_id),
    CONSTRAINT uq_order_items_order_product UNIQUE (order_id, product_id),
    -- Target of the reviews composite FK (verified review must match its line)
    CONSTRAINT uq_order_items_item_product_seller UNIQUE (order_item_id, product_id, seller_id),
    CONSTRAINT fk_order_items_order FOREIGN KEY (order_id)
        REFERENCES core.orders (order_id) ON DELETE CASCADE,
    CONSTRAINT fk_order_items_seller FOREIGN KEY (seller_id)
        REFERENCES core.sellers (seller_id) ON DELETE RESTRICT,
    -- The line's seller must be the seller that lists the product
    CONSTRAINT fk_order_items_product_seller FOREIGN KEY (product_id, seller_id)
        REFERENCES core.products (product_id, seller_id) ON DELETE RESTRICT,
    CONSTRAINT ck_order_items_quantity CHECK (quantity >= 1),
    CONSTRAINT ck_order_items_prices CHECK (unit_price > 0 AND unit_cost_snapshot > 0),
    CONSTRAINT ck_order_items_discount CHECK (discount_amount >= 0 AND line_total >= 0),
    CONSTRAINT ck_order_items_line_total CHECK (line_total = quantity * unit_price - discount_amount)
);
CREATE INDEX IF NOT EXISTS ix_order_items_product ON core.order_items (product_id);
CREATE INDEX IF NOT EXISTS ix_order_items_seller ON core.order_items (seller_id);
CREATE INDEX IF NOT EXISTS ix_order_items_order_seller ON core.order_items (order_id, seller_id);

-- Payment attempts: a failed attempt and its successful retry are separate rows.
CREATE TABLE IF NOT EXISTS core.payments (
    payment_id      BIGINT         NOT NULL,
    order_id        BIGINT         NOT NULL,
    payment_method  TEXT           NOT NULL,
    payment_status  TEXT           NOT NULL,
    amount          NUMERIC(12,2)  NOT NULL,
    installments    SMALLINT       NOT NULL,
    attempted_ts    TIMESTAMPTZ    NOT NULL,
    paid_ts         TIMESTAMPTZ    NULL,
    CONSTRAINT pk_payments PRIMARY KEY (payment_id),
    CONSTRAINT fk_payments_order FOREIGN KEY (order_id)
        REFERENCES core.orders (order_id) ON DELETE CASCADE,
    CONSTRAINT ck_payments_method CHECK (payment_method IN
        ('credit_card', 'debit_card', 'digital_wallet', 'bank_transfer', 'cash_on_delivery')),
    CONSTRAINT ck_payments_status CHECK (payment_status IN ('succeeded', 'failed', 'refunded', 'pending', 'cancelled')),
    CONSTRAINT ck_payments_amount CHECK (amount >= 0),
    CONSTRAINT ck_payments_installments CHECK (installments IN (1, 3, 6, 12)),
    CONSTRAINT ck_payments_paid_ts CHECK ((payment_status IN ('succeeded', 'refunded')) = (paid_ts IS NOT NULL)),
    CONSTRAINT ck_payments_paid_after_attempt CHECK (paid_ts IS NULL OR paid_ts >= attempted_ts),
    CONSTRAINT ck_payments_cod_never_fails CHECK (NOT (payment_method = 'cash_on_delivery' AND payment_status = 'failed'))
);
CREATE INDEX IF NOT EXISTS ix_payments_order ON core.payments (order_id);
-- At most one non-failed (final) payment per order; any number of failed attempts
CREATE UNIQUE INDEX IF NOT EXISTS uq_payments_one_final_per_order
    ON core.payments (order_id) WHERE payment_status <> 'failed';

-- One shipment per (order, seller).
CREATE TABLE IF NOT EXISTS core.shipments (
    shipment_id             BIGINT       NOT NULL,
    order_id                BIGINT       NOT NULL,
    seller_id               BIGINT       NOT NULL,
    carrier                 TEXT         NOT NULL,
    shipping_method         TEXT         NOT NULL,
    shipped_ts              TIMESTAMPTZ  NULL,
    promised_delivery_date  DATE         NOT NULL,
    delivered_ts            TIMESTAMPTZ  NULL,
    shipment_status         TEXT         NOT NULL,
    CONSTRAINT pk_shipments PRIMARY KEY (shipment_id),
    CONSTRAINT uq_shipments_order_seller UNIQUE (order_id, seller_id),
    CONSTRAINT fk_shipments_order FOREIGN KEY (order_id)
        REFERENCES core.orders (order_id) ON DELETE CASCADE,
    CONSTRAINT fk_shipments_seller FOREIGN KEY (seller_id)
        REFERENCES core.sellers (seller_id) ON DELETE RESTRICT,
    CONSTRAINT ck_shipments_carrier CHECK (carrier IN ('carrier_a', 'carrier_b', 'carrier_c', 'carrier_d')),
    CONSTRAINT ck_shipments_method CHECK (shipping_method IN ('standard', 'express', 'economy')),
    CONSTRAINT ck_shipments_status CHECK (shipment_status IN ('label_created', 'in_transit', 'delivered', 'lost')),
    CONSTRAINT ck_shipments_delivered_after_shipped CHECK (delivered_ts IS NULL OR delivered_ts >= shipped_ts),
    CONSTRAINT ck_shipments_delivered_ts CHECK ((shipment_status = 'delivered') = (delivered_ts IS NOT NULL)),
    CONSTRAINT ck_shipments_shipped_ts CHECK ((shipment_status = 'label_created') = (shipped_ts IS NULL))
);
CREATE INDEX IF NOT EXISTS ix_shipments_seller ON core.shipments (seller_id);
CREATE INDEX IF NOT EXISTS ix_shipments_promised ON core.shipments (promised_delivery_date);

-- Returns attach to an order line. Not UNIQUE per line: the KPI catalog allows several return records per
-- line (return_rate counts a line once). The generator emits at most one, which validation enforces.
CREATE TABLE IF NOT EXISTS core.returns (
    return_id      BIGINT         NOT NULL,
    order_item_id  BIGINT         NOT NULL,
    requested_ts   TIMESTAMPTZ    NOT NULL,
    return_reason  TEXT           NOT NULL,
    return_status  TEXT           NOT NULL,
    refund_amount  NUMERIC(12,2)  NULL,
    received_ts    TIMESTAMPTZ    NULL,
    CONSTRAINT pk_returns PRIMARY KEY (return_id),
    CONSTRAINT fk_returns_order_item FOREIGN KEY (order_item_id)
        REFERENCES core.order_items (order_item_id) ON DELETE CASCADE,
    CONSTRAINT ck_returns_reason CHECK (return_reason IN
        ('damaged', 'not_as_described', 'wrong_item', 'size_fit', 'changed_mind')),
    CONSTRAINT ck_returns_status CHECK (return_status IN ('requested', 'approved', 'rejected', 'received', 'refunded')),
    CONSTRAINT ck_returns_refund CHECK ((return_status = 'refunded') = (refund_amount IS NOT NULL)),
    CONSTRAINT ck_returns_refund_positive CHECK (refund_amount IS NULL OR refund_amount > 0),
    CONSTRAINT ck_returns_received_ts CHECK ((return_status IN ('received', 'refunded')) = (received_ts IS NOT NULL)),
    CONSTRAINT ck_returns_received_after_request CHECK (received_ts IS NULL OR received_ts >= requested_ts)
);
CREATE INDEX IF NOT EXISTS ix_returns_order_item ON core.returns (order_item_id);

-- Reviews (ARCHITECTURE.md §4.2 "core.reviews constraints")
CREATE TABLE IF NOT EXISTS core.reviews (
    review_id          BIGINT       NOT NULL,
    order_item_id      BIGINT       NULL,      -- NULL = unverified review
    customer_id        BIGINT       NOT NULL,
    seller_id          BIGINT       NOT NULL,
    product_id         BIGINT       NOT NULL,
    rating             SMALLINT     NOT NULL,
    review_text        TEXT         NULL,
    review_ts          TIMESTAMPTZ  NOT NULL,
    verified_purchase  BOOLEAN      NOT NULL,
    CONSTRAINT pk_reviews PRIMARY KEY (review_id),
    CONSTRAINT fk_reviews_customer FOREIGN KEY (customer_id)
        REFERENCES core.customers (customer_id) ON DELETE RESTRICT,
    CONSTRAINT fk_reviews_order_item FOREIGN KEY (order_item_id)
        REFERENCES core.order_items (order_item_id) ON DELETE RESTRICT,
    -- The product really belongs to that seller
    CONSTRAINT fk_reviews_product_seller FOREIGN KEY (product_id, seller_id)
        REFERENCES core.products (product_id, seller_id) ON DELETE RESTRICT,
    -- A verified review matches its order line (MATCH SIMPLE: skipped when order_item_id IS NULL)
    CONSTRAINT fk_reviews_order_item_product_seller FOREIGN KEY (order_item_id, product_id, seller_id)
        REFERENCES core.order_items (order_item_id, product_id, seller_id) ON DELETE RESTRICT,
    CONSTRAINT ck_reviews_rating CHECK (rating BETWEEN 1 AND 5),
    CONSTRAINT ck_reviews_text CHECK (review_text IS NULL OR length(review_text) BETWEEN 1 AND 5000),
    CONSTRAINT ck_reviews_verified CHECK (verified_purchase = (order_item_id IS NOT NULL))
);
-- At most one review per purchased line
CREATE UNIQUE INDEX IF NOT EXISTS uq_reviews_order_item ON core.reviews (order_item_id) WHERE order_item_id IS NOT NULL;
CREATE INDEX IF NOT EXISTS ix_reviews_seller ON core.reviews (seller_id);
CREATE INDEX IF NOT EXISTS ix_reviews_product ON core.reviews (product_id);
CREATE INDEX IF NOT EXISTS ix_reviews_customer ON core.reviews (customer_id);
