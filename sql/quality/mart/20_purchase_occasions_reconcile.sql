-- Occasions preserve every non-cancelled order exactly once; grouping only on shared attributed session
-- and customer; money reconciles to fct_orders
SELECT 'order in occasions' AS issue, o.order_id FROM mart.fct_orders o
LEFT JOIN (SELECT unnest(order_ids) AS order_id FROM mart.fct_purchase_occasions) u USING (order_id)
WHERE NOT o.is_cancelled AND u.order_id IS NULL
UNION ALL SELECT 'duplicate order', order_id FROM (SELECT unnest(order_ids) AS order_id FROM mart.fct_purchase_occasions) d
GROUP BY order_id HAVING count(*) > 1
UNION ALL SELECT 'cancelled order in occasion', u.order_id
FROM (SELECT unnest(order_ids) AS order_id FROM mart.fct_purchase_occasions) u JOIN mart.fct_orders o USING (order_id) WHERE o.is_cancelled
UNION ALL SELECT 'grouping without evidence', b.order_id FROM mart.bridge_order_occasion b
JOIN mart.fct_orders o USING (order_id)
WHERE b.occasion_id <> b.order_id AND (NOT o.is_attributed OR o.attributed_session_id IS DISTINCT FROM b.attributed_session_id
      OR o.customer_id <> (SELECT customer_id FROM mart.fct_orders WHERE order_id = b.occasion_id)
      OR (SELECT attributed_session_id FROM mart.fct_orders WHERE order_id = b.occasion_id) IS DISTINCT FROM o.attributed_session_id)
UNION ALL SELECT 'money', NULL
WHERE (SELECT sum(merchandise) FROM mart.fct_purchase_occasions) <> (SELECT sum(merchandise_net) FROM mart.fct_orders WHERE NOT is_cancelled)
   OR (SELECT sum(nmv) FROM mart.fct_purchase_occasions) <> (SELECT sum(nmv) FROM mart.fct_orders WHERE NOT is_cancelled)
   OR (SELECT sum(net_revenue) FROM mart.fct_purchase_occasions) <> (SELECT sum(net_revenue) FROM mart.fct_orders WHERE NOT is_cancelled)
