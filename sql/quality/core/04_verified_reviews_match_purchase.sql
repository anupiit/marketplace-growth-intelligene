-- Verified reviewer is the order's customer, and the review comes after delivery of that line
SELECT count(*) AS violations
FROM core.reviews r
JOIN core.order_items i ON i.order_item_id = r.order_item_id
JOIN core.orders o ON o.order_id = i.order_id
LEFT JOIN core.shipments s ON s.order_id = i.order_id AND s.seller_id = i.seller_id
WHERE r.customer_id <> o.customer_id OR s.delivered_ts IS NULL OR r.review_ts < s.delivered_ts;
