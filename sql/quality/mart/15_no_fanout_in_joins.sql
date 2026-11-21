-- Structural fanout guards: <= 1 verified review per line; line->shipment consistent; every
-- non-cancelled line has its shipment; shipments per order = sellers per order
SELECT 'line with >1 verified review' AS issue, order_item_id FROM mart.fct_reviews
WHERE order_item_id IS NOT NULL GROUP BY order_item_id HAVING count(*) > 1
UNION ALL SELECT 'line shipment mismatch', i.order_item_id FROM mart.fct_order_items i
JOIN mart.fct_shipments s ON s.shipment_id = i.shipment_id
WHERE s.order_id <> i.order_id OR s.seller_id <> i.seller_id
UNION ALL SELECT 'non-cancelled line without shipment', i.order_item_id FROM mart.fct_order_items i
WHERE NOT i.is_cancelled_order AND i.shipment_id IS NULL
UNION ALL SELECT 'seller_count vs shipments', o.order_id FROM mart.fct_orders o
JOIN (SELECT order_id, count(*) AS n FROM mart.fct_shipments GROUP BY order_id) s ON s.order_id = o.order_id
WHERE NOT o.is_cancelled AND s.n <> o.seller_count
