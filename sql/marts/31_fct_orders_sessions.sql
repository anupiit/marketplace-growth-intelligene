-- =============================================================================================
-- fct_orders. GRAIN: one row per order. Money columns are rolled up from fct_order_items
-- (one aggregate per order), never joined back to lines, so order-level values can't multiply.
--
-- Attribution follows config/kpi_definitions.yaml#conversion_attribution exactly, with the same
-- rule precedence as mgip.analytics.attribution:
--   no_session > unknown_session > ineligible_session > outside_window > customer_mismatch > attributed
-- =============================================================================================
DROP TABLE IF EXISTS mart.fct_orders CASCADE;
CREATE TABLE mart.fct_orders (
    order_id                      BIGINT         NOT NULL,
    customer_id                   BIGINT         NOT NULL,
    session_id                    BIGINT         NULL,       -- checkout session as recorded in core
    order_ts                      TIMESTAMPTZ    NOT NULL,
    order_date                    DATE           NOT NULL,
    order_month                   DATE           NOT NULL,
    order_status                  TEXT           NOT NULL,
    is_cancelled                  BOOLEAN        NOT NULL,
    cancellation_reason           TEXT           NULL,
    cancelled_ts                  TIMESTAMPTZ    NULL,
    is_seller_fault_cancellation  BOOLEAN        NOT NULL,   -- order level (platform), any seller count
    fault_cancellation_attribution TEXT          NULL,       -- single_seller | unattributed_multi_seller
    promo_code                    TEXT           NULL,
    is_first_order                BOOLEAN        NOT NULL,   -- the customer's first non-cancelled order
    currency                      CHAR(3)        NOT NULL,
    items_subtotal                NUMERIC(12,2)  NOT NULL,
    discount_amount               NUMERIC(12,2)  NOT NULL,
    shipping_fee                  NUMERIC(12,2)  NOT NULL,
    tax_amount                    NUMERIC(12,2)  NOT NULL,
    total_amount                  NUMERIC(12,2)  NOT NULL,
    line_count                    INTEGER        NOT NULL,
    seller_count                  INTEGER        NOT NULL,
    item_quantity                 INTEGER        NOT NULL,
    gmv                           NUMERIC(14,2)  NOT NULL,   -- SUM(quantity * unit_price), all statuses
    merchandise_net               NUMERIC(14,2)  NOT NULL,   -- SUM(line_total), all statuses
    refund_amount_completed       NUMERIC(14,2)  NOT NULL,
    nmv                           NUMERIC(14,2)  NOT NULL,
    net_revenue                   NUMERIC(20,6)  NOT NULL,
    attribution_reason            TEXT           NOT NULL,
    is_attributed                 BOOLEAN        NOT NULL,
    attributed_session_id         BIGINT         NULL,
    CONSTRAINT pk_fct_orders PRIMARY KEY (order_id),
    CONSTRAINT ck_fo_gmv CHECK (gmv = items_subtotal),
    CONSTRAINT ck_fo_merch CHECK (merchandise_net = items_subtotal - discount_amount),
    CONSTRAINT ck_fo_nmv_cancelled CHECK (NOT is_cancelled OR nmv = 0),
    CONSTRAINT ck_fo_lines CHECK (line_count >= 1 AND seller_count BETWEEN 1 AND line_count),
    CONSTRAINT ck_fo_reason CHECK (attribution_reason IN ('attributed', 'no_session', 'unknown_session',
        'ineligible_session', 'outside_window', 'customer_mismatch')),
    CONSTRAINT ck_fo_attributed CHECK (is_attributed = (attribution_reason = 'attributed')),
    CONSTRAINT ck_fo_attributed_session CHECK ((attributed_session_id IS NOT NULL) = is_attributed),
    CONSTRAINT ck_fo_first_not_cancelled CHECK (NOT (is_first_order AND is_cancelled)),
    CONSTRAINT ck_fo_fault_attribution CHECK ((fault_cancellation_attribution IS NOT NULL) = is_seller_fault_cancellation
        AND (fault_cancellation_attribution IS NULL
             OR fault_cancellation_attribution = CASE WHEN seller_count = 1 THEN 'single_seller'
                                                     ELSE 'unattributed_multi_seller' END))
);

INSERT INTO mart.fct_orders (
    order_id, customer_id, session_id, order_ts, order_date, order_month, order_status, is_cancelled,
    cancellation_reason, cancelled_ts, is_seller_fault_cancellation, fault_cancellation_attribution,
    promo_code, is_first_order,
    currency, items_subtotal, discount_amount, shipping_fee, tax_amount, total_amount, line_count,
    seller_count, item_quantity, gmv, merchandise_net, refund_amount_completed, nmv, net_revenue,
    attribution_reason, is_attributed, attributed_session_id
)
WITH p AS (SELECT * FROM mart.kpi_params),
lines AS (
    SELECT order_id, count(*) AS line_count, count(DISTINCT seller_id) AS seller_count,
           sum(quantity) AS qty, sum(gross_value) AS gmv, sum(line_total) AS merch,
           sum(refund_amount_completed) AS refunds, sum(nmv_amount) AS nmv,
           sum(net_revenue_amount) AS net_revenue
    FROM mart.fct_order_items GROUP BY order_id
),
attr AS (
    SELECT o.order_id,
        CASE
            WHEN o.session_id IS NULL THEN 'no_session'
            WHEN s.session_id IS NULL THEN 'unknown_session'
            WHEN NOT (s.session_start_ts IS NOT NULL
                      AND (s.session_end_ts IS NULL OR s.session_end_ts >= s.session_start_ts)
                      AND (NOT p.exclude_bot_sessions OR NOT s.is_bot_traffic)) THEN 'ineligible_session'
            WHEN NOT (o.order_ts >= s.session_start_ts
                      AND o.order_ts <= coalesce(s.session_end_ts, s.session_start_ts) + p.attribution_window)
                THEN 'outside_window'
            WHEN p.require_customer_match AND s.customer_id IS NOT NULL AND s.customer_id <> o.customer_id
                THEN 'customer_mismatch'
            ELSE 'attributed'
        END AS reason
    FROM core.orders o
    CROSS JOIN p
    LEFT JOIN core.sessions s ON s.session_id = o.session_id
)
SELECT
    o.order_id, o.customer_id, o.session_id, o.order_ts, (o.order_ts AT TIME ZONE 'UTC')::date,
    date_trunc('month', o.order_ts AT TIME ZONE 'UTC')::date, o.order_status,
    o.order_status = 'cancelled', o.cancellation_reason, o.cancelled_ts,
    (o.order_status = 'cancelled' AND o.cancellation_reason = ANY (p.seller_fault_cancellation_reasons)),
    CASE WHEN o.order_status = 'cancelled' AND o.cancellation_reason = ANY (p.seller_fault_cancellation_reasons)
         THEN CASE WHEN l.seller_count = 1 THEN 'single_seller' ELSE 'unattributed_multi_seller' END END,
    o.promo_code, coalesce(dc.first_order_id = o.order_id, false), o.currency,
    o.items_subtotal, o.discount_amount, o.shipping_fee, o.tax_amount, o.total_amount,
    l.line_count, l.seller_count, l.qty, l.gmv, l.merch, l.refunds, l.nmv, l.net_revenue,
    a.reason, a.reason = 'attributed', CASE WHEN a.reason = 'attributed' THEN o.session_id END
FROM core.orders o
CROSS JOIN p
JOIN lines l ON l.order_id = o.order_id
JOIN attr a ON a.order_id = o.order_id
JOIN mart.dim_customer dc ON dc.customer_id = o.customer_id;

-- Foreign keys added after the bulk insert: validated in one set-based pass
ALTER TABLE mart.fct_orders
    ADD CONSTRAINT fk_fo_customer FOREIGN KEY (customer_id) REFERENCES mart.dim_customer (customer_id),
    ADD CONSTRAINT fk_fo_order_date FOREIGN KEY (order_date) REFERENCES mart.dim_date (date_key);

CREATE INDEX ix_fo_customer_ts ON mart.fct_orders (customer_id, order_ts);
CREATE INDEX ix_fo_order_month ON mart.fct_orders (order_month);
CREATE INDEX ix_fo_attributed_session ON mart.fct_orders (attributed_session_id) WHERE attributed_session_id IS NOT NULL;

ALTER TABLE mart.fct_order_items
    ADD CONSTRAINT fk_foi_order FOREIGN KEY (order_id) REFERENCES mart.fct_orders (order_id);

-- =============================================================================================
-- fct_sessions. GRAIN: one row per session. ONE scan of core.sessions, left-joined to the
-- attributed orders pre-aggregated per session. A session with several orders counts once as
-- converted; attributed_order_count keeps the order count.
-- =============================================================================================
DROP TABLE IF EXISTS mart.fct_sessions CASCADE;
CREATE TABLE mart.fct_sessions (
    session_id              BIGINT       NOT NULL,
    customer_id             BIGINT       NULL,      -- NULL = anonymous at session level
    resolved_customer_id    BIGINT       NULL,      -- session customer, else the first attributed order's
    session_start_ts        TIMESTAMPTZ  NOT NULL,
    session_end_ts          TIMESTAMPTZ  NULL,
    session_date            DATE         NOT NULL,  -- KPI period: session_start_ts (UTC day)
    session_month           DATE         NOT NULL,
    channel                 TEXT         NOT NULL,
    device_type             TEXT         NOT NULL,
    landing_page_type       TEXT         NOT NULL,
    pages_viewed            SMALLINT     NOT NULL,
    added_to_cart           BOOLEAN      NOT NULL,
    is_bounce               BOOLEAN      NOT NULL,
    is_bot_traffic          BOOLEAN      NOT NULL,
    is_anonymous            BOOLEAN      NOT NULL,
    is_eligible             BOOLEAN      NOT NULL,
    attributed_order_count  INTEGER      NOT NULL,
    is_converted            BOOLEAN      NOT NULL,
    CONSTRAINT pk_fct_sessions PRIMARY KEY (session_id),
    CONSTRAINT ck_fs_converted CHECK (is_converted = (is_eligible AND attributed_order_count > 0)),
    CONSTRAINT ck_fs_orders_need_eligibility CHECK (attributed_order_count = 0 OR is_eligible),
    CONSTRAINT ck_fs_anonymous CHECK (is_anonymous = (customer_id IS NULL))
);

INSERT INTO mart.fct_sessions (
    session_id, customer_id, resolved_customer_id, session_start_ts, session_end_ts, session_date,
    session_month, channel, device_type, landing_page_type, pages_viewed, added_to_cart, is_bounce,
    is_bot_traffic, is_anonymous, is_eligible, attributed_order_count, is_converted
)
WITH p AS (SELECT * FROM mart.kpi_params),
att AS (
    SELECT attributed_session_id AS session_id, count(*) AS n,
           (array_agg(customer_id ORDER BY order_ts, order_id))[1] AS first_customer_id
    FROM mart.fct_orders WHERE is_attributed
    GROUP BY attributed_session_id
),
s AS (
    SELECT cs.*,
           (cs.session_start_ts IS NOT NULL
            AND (cs.session_end_ts IS NULL OR cs.session_end_ts >= cs.session_start_ts)
            AND (NOT p.exclude_bot_sessions OR NOT cs.is_bot_traffic)) AS eligible
    FROM core.sessions cs CROSS JOIN p
)
SELECT
    s.session_id, s.customer_id, coalesce(s.customer_id, att.first_customer_id),
    s.session_start_ts, s.session_end_ts, (s.session_start_ts AT TIME ZONE 'UTC')::date,
    date_trunc('month', s.session_start_ts AT TIME ZONE 'UTC')::date,
    s.channel, s.device_type, s.landing_page_type, s.pages_viewed, s.added_to_cart, s.is_bounce,
    s.is_bot_traffic, s.customer_id IS NULL, s.eligible, coalesce(att.n, 0),
    s.eligible AND coalesce(att.n, 0) > 0
FROM s
LEFT JOIN att ON att.session_id = s.session_id;

-- Foreign keys added after the bulk insert: validated in one set-based pass
ALTER TABLE mart.fct_sessions
    ADD CONSTRAINT fk_fs_customer FOREIGN KEY (customer_id) REFERENCES mart.dim_customer (customer_id),
    ADD CONSTRAINT fk_fs_resolved FOREIGN KEY (resolved_customer_id) REFERENCES mart.dim_customer (customer_id),
    ADD CONSTRAINT fk_fs_date FOREIGN KEY (session_date) REFERENCES mart.dim_date (date_key);

CREATE INDEX ix_fs_session_month ON mart.fct_sessions (session_month);

ALTER TABLE mart.fct_orders
    ADD CONSTRAINT fk_fo_attributed_session FOREIGN KEY (attributed_session_id)
        REFERENCES mart.fct_sessions (session_id);
