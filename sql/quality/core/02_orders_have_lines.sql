SELECT count(*) AS violations
FROM core.orders o
WHERE NOT EXISTS (SELECT 1 FROM core.order_items i WHERE i.order_id = o.order_id);
