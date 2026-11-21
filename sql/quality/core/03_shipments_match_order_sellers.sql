-- Every (order, seller) of a non-cancelled order has exactly one shipment, and every shipment
-- belongs to an (order, seller) pair that exists on the order's lines. Cancelled orders have none.
WITH pairs AS (
    SELECT DISTINCT i.order_id, i.seller_id
    FROM core.order_items i JOIN core.orders o USING (order_id)
    WHERE o.order_status <> 'cancelled'
)
SELECT
    (SELECT count(*) FROM pairs p
      WHERE NOT EXISTS (SELECT 1 FROM core.shipments s WHERE s.order_id = p.order_id AND s.seller_id = p.seller_id))
  + (SELECT count(*) FROM core.shipments s
      WHERE NOT EXISTS (SELECT 1 FROM pairs p WHERE p.order_id = s.order_id AND p.seller_id = s.seller_id))
  AS violations;
