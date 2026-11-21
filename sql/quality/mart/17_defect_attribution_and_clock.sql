-- Seller-defect interpretation guards (Phase 4 audit):
--  * out-of-stock cancellations charged to a seller only on single-seller orders; every seller-fault
--    cancelled line is either attributed or unattributed, never both, never neither
--  * the handling clock starts at order_ts for cash on delivery and at payment capture otherwise;
--    never-paid lines have no deadline and can't be late
--  * late handling agrees with the timestamps
--  * the order-level attribution label agrees with the lines
WITH p AS (SELECT * FROM mart.kpi_params),
pay AS (SELECT order_id, payment_method, paid_ts FROM core.payments WHERE payment_status <> 'failed')
SELECT 'charged on multi-seller order' AS issue, i.order_item_id FROM mart.fct_order_items i
WHERE i.is_seller_fault_cancellation AND i.order_seller_count > 1
UNION ALL SELECT 'fault cancellation not classified', i.order_item_id
FROM mart.fct_order_items i JOIN mart.fct_orders o ON o.order_id = i.order_id
WHERE o.is_seller_fault_cancellation AND (i.is_seller_fault_cancellation = i.is_unattributed_fault_cancellation)
UNION ALL SELECT 'non-fault line classified', i.order_item_id
FROM mart.fct_order_items i JOIN mart.fct_orders o ON o.order_id = i.order_id
WHERE NOT o.is_seller_fault_cancellation AND (i.is_seller_fault_cancellation OR i.is_unattributed_fault_cancellation)
UNION ALL SELECT 'order attribution label', o.order_id FROM mart.fct_orders o
WHERE o.is_seller_fault_cancellation
  AND o.fault_cancellation_attribution <> CASE WHEN o.seller_count = 1 THEN 'single_seller' ELSE 'unattributed_multi_seller' END
UNION ALL SELECT 'handling clock start', i.order_item_id FROM mart.fct_order_items i
LEFT JOIN pay ON pay.order_id = i.order_id
WHERE i.handling_start_ts IS DISTINCT FROM CASE WHEN pay.payment_method = 'cash_on_delivery' THEN i.order_ts ELSE pay.paid_ts END
UNION ALL SELECT 'late flag vs timestamps', i.order_item_id FROM mart.fct_order_items i CROSS JOIN p
WHERE i.is_late_handling <> CASE
        WHEN i.handling_deadline_ts IS NULL THEN false
        WHEN i.shipped_ts IS NOT NULL THEN i.shipped_ts > i.handling_deadline_ts
        ELSE i.handling_deadline_ts <= coalesce(i.cancelled_ts, p.snapshot_ts) END
UNION ALL SELECT 'late although cancelled before deadline', i.order_item_id FROM mart.fct_order_items i
WHERE i.is_late_handling AND i.cancelled_ts < i.handling_deadline_ts
