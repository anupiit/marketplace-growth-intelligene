-- items_subtotal = SUM(quantity * unit_price) and discount_amount = SUM(line discounts)
SELECT count(*) AS violations
FROM core.orders o
JOIN (SELECT order_id, sum(quantity * unit_price) AS gross, sum(discount_amount) AS disc
      FROM core.order_items GROUP BY order_id) l USING (order_id)
WHERE o.items_subtotal <> l.gross OR o.discount_amount <> l.disc;
