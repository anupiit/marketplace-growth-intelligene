-- Returns only for delivered lines, requested on or after delivery, refund not above line total
SELECT count(*) AS violations
FROM core.returns r
JOIN core.order_items i ON i.order_item_id = r.order_item_id
LEFT JOIN core.shipments s ON s.order_id = i.order_id AND s.seller_id = i.seller_id
WHERE s.delivered_ts IS NULL OR r.requested_ts < s.delivered_ts OR r.refund_amount > i.line_total;
