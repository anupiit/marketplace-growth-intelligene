-- Order-level money equals the sum of its lines for every order
SELECT o.order_id FROM mart.fct_orders o
JOIN (SELECT order_id, sum(gross_value) g, sum(nmv_amount) n, sum(net_revenue_amount) r, sum(line_total) m, count(*) c
      FROM mart.fct_order_items GROUP BY order_id) l USING (order_id)
WHERE o.gmv <> l.g OR o.nmv <> l.n OR o.net_revenue <> l.r OR o.merchandise_net <> l.m OR o.line_count <> l.c
