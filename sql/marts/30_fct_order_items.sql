-- =============================================================================================
-- fct_order_items. GRAIN: one row per order line (core.order_items.order_item_id).
--
-- The atomic fact for every money KPI (GMV, NMV, net revenue, margin) and seller defects.
-- Fanout control: returns, reviews and payments are pre-aggregated to ONE row per line or order
-- before joining. The shipment join is 1:1 because core enforces UNIQUE (order_id, seller_id). The
-- row count therefore equals core.order_items, which sql/quality/mart asserts.
--
-- Seller-defect interpretations (audited; docs/DATA_PLATFORM.md, "Business definitions"):
--  (a) Out-of-stock cancellation is recorded per ORDER. It's charged to a seller only when evidence
--      identifies that seller: a single-seller order. On multi-seller orders it's kept as an
--      unattributed seller-fault cancellation (platform level) and never charged to any seller.
--  (b) The handling clock starts when the order becomes shippable: order_ts for cash on delivery,
--      the captured payment time for prepaid methods. An order never paid has no handling
--      obligation. Late = not shipped by start + SLA while the order was still open.
--  (c) Return timestamps for as-of use: the first seller-fault request of ANY final status (a later
--      rejection can't be dated) and the first evidence that a request was not rejected (received).
-- Point-in-time columns (*_ts) record when each event became observable, so trailing-window seller
-- risk can be evaluated as of any snapshot without look-ahead.
-- =============================================================================================
DROP TABLE IF EXISTS mart.fct_order_items CASCADE;
CREATE TABLE mart.fct_order_items (
    order_item_id                     BIGINT         NOT NULL,
    order_id                          BIGINT         NOT NULL,
    product_id                        BIGINT         NOT NULL,
    seller_id                         BIGINT         NOT NULL,
    customer_id                       BIGINT         NOT NULL,
    order_ts                          TIMESTAMPTZ    NOT NULL,
    order_date                        DATE           NOT NULL,
    order_month                       DATE           NOT NULL,
    order_seller_count                INTEGER        NOT NULL,   -- distinct sellers on the order
    is_cancelled_order                BOOLEAN        NOT NULL,
    cancelled_ts                      TIMESTAMPTZ    NULL,
    quantity                          SMALLINT       NOT NULL,
    unit_price                        NUMERIC(12,2)  NOT NULL,   -- price snapshot at order time
    unit_cost_snapshot                NUMERIC(12,2)  NOT NULL,   -- cost snapshot at order time
    discount_amount                   NUMERIC(12,2)  NOT NULL,
    line_total                        NUMERIC(12,2)  NOT NULL,   -- after discounts
    gross_value                       NUMERIC(14,2)  NOT NULL,   -- quantity * unit_price (GMV contribution)
    cogs_amount                       NUMERIC(14,2)  NOT NULL,   -- quantity * unit_cost_snapshot
    commission_rate                   NUMERIC(5,4)   NOT NULL,   -- category rate (static: no rate history exists)
    refund_amount_completed           NUMERIC(12,2)  NOT NULL,   -- completed refunds on this line (0 if none)
    nmv_amount                        NUMERIC(14,2)  NOT NULL,   -- 0 for cancelled orders, else line_total - refunds
    net_revenue_amount                NUMERIC(20,6)  NOT NULL,   -- nmv_amount * commission_rate (unrounded)
    has_return_request                BOOLEAN        NOT NULL,   -- >= 1 return whose final status <> 'rejected'
    has_completed_return              BOOLEAN        NOT NULL,   -- >= 1 return in completed_return_statuses
    is_kept_line                      BOOLEAN        NOT NULL,   -- non-cancelled and no completed return
    shipment_id                       BIGINT         NULL,       -- NULL for cancelled orders
    shipped_ts                        TIMESTAMPTZ    NULL,
    delivered_ts                      TIMESTAMPTZ    NULL,
    is_delivered                      BOOLEAN        NOT NULL,
    is_return_mature                  BOOLEAN        NOT NULL,   -- delivered >= return_window before the snapshot
    payment_method                    TEXT           NULL,       -- method of the final (non-failed) payment
    handling_start_ts                 TIMESTAMPTZ    NULL,       -- order_ts (COD) or payment time; NULL if never paid
    handling_deadline_ts              TIMESTAMPTZ    NULL,       -- handling_start_ts + seller_handling_sla
    is_seller_fault_cancellation      BOOLEAN        NOT NULL,   -- defect (a): attributed (single-seller order)
    is_unattributed_fault_cancellation BOOLEAN       NOT NULL,   -- seller-fault reason on a multi-seller order
    is_late_handling                  BOOLEAN        NOT NULL,   -- defect (b)
    is_seller_fault_return            BOOLEAN        NOT NULL,   -- defect (c), as known at the data end
    seller_fault_return_ts            TIMESTAMPTZ    NULL,       -- first non-rejected (final status) fault request
    seller_fault_return_request_ts    TIMESTAMPTZ    NULL,       -- first fault request of ANY final status
    has_negative_verified_review      BOOLEAN        NOT NULL,   -- defect (d)
    negative_review_ts                TIMESTAMPTZ    NULL,
    is_defect                         BOOLEAN        NOT NULL,   -- any of (a)-(d), counted once per line
    CONSTRAINT pk_fct_order_items PRIMARY KEY (order_item_id),
    CONSTRAINT ck_foi_gross CHECK (gross_value = quantity * unit_price),
    CONSTRAINT ck_foi_line_total CHECK (line_total = gross_value - discount_amount),
    CONSTRAINT ck_foi_nmv CHECK (nmv_amount = CASE WHEN is_cancelled_order THEN 0
                                                  ELSE line_total - refund_amount_completed END),
    CONSTRAINT ck_foi_net_revenue CHECK (net_revenue_amount = nmv_amount * commission_rate),
    CONSTRAINT ck_foi_refund CHECK (refund_amount_completed >= 0 AND refund_amount_completed <= line_total),
    CONSTRAINT ck_foi_kept CHECK (is_kept_line = (NOT is_cancelled_order AND NOT has_completed_return)),
    CONSTRAINT ck_foi_delivered CHECK (is_delivered = (delivered_ts IS NOT NULL)),
    CONSTRAINT ck_foi_mature CHECK (NOT is_return_mature OR is_delivered),
    CONSTRAINT ck_foi_cancelled_no_shipment CHECK (NOT is_cancelled_order OR shipment_id IS NULL),
    CONSTRAINT ck_foi_deadline CHECK ((handling_deadline_ts IS NULL) = (handling_start_ts IS NULL)),
    CONSTRAINT ck_foi_unpaid_not_late CHECK (handling_start_ts IS NOT NULL OR NOT is_late_handling),
    CONSTRAINT ck_foi_cancel_attribution CHECK (NOT (is_seller_fault_cancellation AND is_unattributed_fault_cancellation)
        AND (NOT is_seller_fault_cancellation OR order_seller_count = 1)
        AND (NOT is_unattributed_fault_cancellation OR order_seller_count > 1)),
    CONSTRAINT ck_foi_fault_return_ts CHECK (seller_fault_return_ts IS NULL
        OR seller_fault_return_request_ts <= seller_fault_return_ts),
    CONSTRAINT ck_foi_defect CHECK (is_defect = (is_seller_fault_cancellation OR is_late_handling
                                                OR is_seller_fault_return OR has_negative_verified_review))
);

INSERT INTO mart.fct_order_items (
    order_item_id, order_id, product_id, seller_id, customer_id, order_ts, order_date, order_month,
    order_seller_count, is_cancelled_order, cancelled_ts, quantity, unit_price, unit_cost_snapshot,
    discount_amount, line_total, gross_value, cogs_amount, commission_rate, refund_amount_completed,
    nmv_amount, net_revenue_amount, has_return_request, has_completed_return, is_kept_line, shipment_id,
    shipped_ts, delivered_ts, is_delivered, is_return_mature, payment_method, handling_start_ts,
    handling_deadline_ts, is_seller_fault_cancellation, is_unattributed_fault_cancellation,
    is_late_handling, is_seller_fault_return, seller_fault_return_ts, seller_fault_return_request_ts,
    has_negative_verified_review, negative_review_ts, is_defect
)
WITH p AS (SELECT * FROM mart.kpi_params),
ret AS (   -- pre-aggregated to the line grain: no fanout from multiple return records
    SELECT r.order_item_id,
           coalesce(sum(r.refund_amount) FILTER (WHERE r.return_status = ANY (p.completed_return_statuses)), 0)
               AS refund_completed,
           bool_or(r.return_status <> 'rejected') AS has_request,
           bool_or(r.return_status = ANY (p.completed_return_statuses)) AS has_completed,
           min(r.requested_ts) FILTER (WHERE r.return_status <> 'rejected'
                                         AND r.return_reason = ANY (p.seller_fault_return_reasons))
               AS fault_return_ts,
           min(r.requested_ts) FILTER (WHERE r.return_reason = ANY (p.seller_fault_return_reasons))
               AS fault_request_ts
    FROM core.returns r CROSS JOIN p
    GROUP BY r.order_item_id
),
rev AS (   -- verified reviews only (order_item_id NOT NULL), one row per line
    SELECT v.order_item_id,
           min(v.review_ts) FILTER (WHERE v.rating <= p.negative_review_max_rating) AS negative_ts
    FROM core.reviews v CROSS JOIN p
    WHERE v.order_item_id IS NOT NULL
    GROUP BY v.order_item_id
),
pay AS (   -- the single final (non-failed) payment per order (core partial unique index)
    SELECT order_id, payment_method, paid_ts FROM core.payments WHERE payment_status <> 'failed'
),
sellers_per_order AS (
    SELECT order_id, count(DISTINCT seller_id) AS n FROM core.order_items GROUP BY order_id
),
base AS (
    SELECT
        i.*, o.customer_id, o.order_ts, o.order_status, o.cancelled_ts, o.cancellation_reason,
        c.commission_rate, s.shipment_id, s.shipped_ts, s.delivered_ts, spo.n AS order_seller_count,
        pay.payment_method,
        CASE WHEN pay.payment_method = 'cash_on_delivery' THEN o.order_ts ELSE pay.paid_ts END AS handling_start,
        coalesce(ret.refund_completed, 0) AS refund_completed,
        coalesce(ret.has_request, false) AS has_request,
        coalesce(ret.has_completed, false) AS has_completed,
        ret.fault_return_ts, ret.fault_request_ts, rev.negative_ts,
        o.order_status = 'cancelled' AS is_cancelled,
        p.snapshot_ts, p.return_window, p.seller_handling_sla, p.seller_fault_cancellation_reasons
    FROM core.order_items i
    JOIN core.orders o ON o.order_id = i.order_id
    JOIN core.products pr ON pr.product_id = i.product_id
    JOIN core.categories c ON c.category_id = pr.category_id
    JOIN sellers_per_order spo ON spo.order_id = i.order_id
    CROSS JOIN p
    LEFT JOIN pay ON pay.order_id = i.order_id
    LEFT JOIN core.shipments s ON s.order_id = i.order_id AND s.seller_id = i.seller_id   -- 1:1
    LEFT JOIN ret ON ret.order_item_id = i.order_item_id
    LEFT JOIN rev ON rev.order_item_id = i.order_item_id
),
flags AS (
    SELECT b.*,
        b.handling_start + b.seller_handling_sla AS deadline,
        CASE WHEN b.is_cancelled THEN 0 ELSE b.line_total - b.refund_completed END AS nmv,
        (b.is_cancelled AND b.cancellation_reason = ANY (b.seller_fault_cancellation_reasons)) AS fault_cancel_any
    FROM base b
),
defects AS (
    SELECT f.*,
        (f.fault_cancel_any AND f.order_seller_count = 1) AS f_cancel,
        (f.fault_cancel_any AND f.order_seller_count > 1) AS f_cancel_unattributed,
        -- Late handling (defect b): only once a handling obligation exists (shippable order).
        -- Shipped after the deadline, or not shipped by the deadline while the order was still
        -- open (not cancelled before the deadline) and the deadline has passed by the snapshot.
        CASE WHEN f.deadline IS NULL THEN false
             WHEN f.shipped_ts IS NOT NULL THEN f.shipped_ts > f.deadline
             ELSE f.deadline <= coalesce(f.cancelled_ts, f.snapshot_ts) END AS f_late,
        f.fault_return_ts IS NOT NULL AS f_return,
        f.negative_ts IS NOT NULL AS f_review
    FROM flags f
)
SELECT
    d.order_item_id, d.order_id, d.product_id, d.seller_id, d.customer_id, d.order_ts,
    (d.order_ts AT TIME ZONE 'UTC')::date, date_trunc('month', d.order_ts AT TIME ZONE 'UTC')::date,
    d.order_seller_count, d.is_cancelled, d.cancelled_ts, d.quantity, d.unit_price, d.unit_cost_snapshot,
    d.discount_amount, d.line_total, d.quantity * d.unit_price, d.quantity * d.unit_cost_snapshot,
    d.commission_rate, d.refund_completed, d.nmv, d.nmv * d.commission_rate, d.has_request,
    d.has_completed, (NOT d.is_cancelled AND NOT d.has_completed), d.shipment_id, d.shipped_ts,
    d.delivered_ts, d.delivered_ts IS NOT NULL,
    coalesce(d.delivered_ts <= d.snapshot_ts - d.return_window, false),
    d.payment_method, d.handling_start, d.deadline, d.f_cancel, d.f_cancel_unattributed, d.f_late,
    d.f_return, d.fault_return_ts, d.fault_request_ts, d.f_review, d.negative_ts,
    (d.f_cancel OR d.f_late OR d.f_return OR d.f_review)
FROM defects d;

-- Foreign keys added after the bulk insert: validated in one set-based pass
ALTER TABLE mart.fct_order_items
    ADD CONSTRAINT fk_foi_product FOREIGN KEY (product_id) REFERENCES mart.dim_product (product_id),
    ADD CONSTRAINT fk_foi_seller FOREIGN KEY (seller_id) REFERENCES mart.dim_seller (seller_id),
    ADD CONSTRAINT fk_foi_customer FOREIGN KEY (customer_id) REFERENCES mart.dim_customer (customer_id),
    ADD CONSTRAINT fk_foi_order_date FOREIGN KEY (order_date) REFERENCES mart.dim_date (date_key);

CREATE INDEX ix_foi_order ON mart.fct_order_items (order_id);
CREATE INDEX ix_foi_seller_order_ts ON mart.fct_order_items (seller_id, order_ts);
CREATE INDEX ix_foi_order_ts ON mart.fct_order_items (order_ts);
CREATE INDEX ix_foi_product ON mart.fct_order_items (product_id);
