SELECT count(*) AS violations
FROM core.order_items i
JOIN core.orders o ON o.order_id = i.order_id
JOIN core.products p ON p.product_id = i.product_id
WHERE p.created_ts > o.order_ts;
