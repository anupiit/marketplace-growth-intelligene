-- Fact keys resolve to dimensions and parent facts (FKs enforce most; this makes it explicit)
SELECT 'order_items->orders' AS rel, count(*) AS n FROM mart.fct_order_items i LEFT JOIN mart.fct_orders o USING (order_id) WHERE o.order_id IS NULL HAVING count(*) > 0
UNION ALL SELECT 'shipments->orders', count(*) FROM mart.fct_shipments s LEFT JOIN mart.fct_orders o USING (order_id) WHERE o.order_id IS NULL HAVING count(*) > 0
UNION ALL SELECT 'returns->items', count(*) FROM mart.fct_returns r LEFT JOIN mart.fct_order_items i USING (order_item_id) WHERE i.order_item_id IS NULL HAVING count(*) > 0
UNION ALL SELECT 'reviews->items', count(*) FROM mart.fct_reviews r LEFT JOIN mart.fct_order_items i ON i.order_item_id = r.order_item_id WHERE r.order_item_id IS NOT NULL AND i.order_item_id IS NULL HAVING count(*) > 0
UNION ALL SELECT 'items->product seller', count(*) FROM mart.fct_order_items i JOIN mart.dim_product p USING (product_id) WHERE p.seller_id <> i.seller_id HAVING count(*) > 0
UNION ALL SELECT 'orders->customer', count(*) FROM mart.fct_orders o LEFT JOIN mart.dim_customer c USING (customer_id) WHERE c.customer_id IS NULL HAVING count(*) > 0
UNION ALL SELECT 'sessions->resolved customer', count(*) FROM mart.fct_sessions s LEFT JOIN mart.dim_customer c ON c.customer_id = s.resolved_customer_id WHERE s.resolved_customer_id IS NOT NULL AND c.customer_id IS NULL HAVING count(*) > 0
