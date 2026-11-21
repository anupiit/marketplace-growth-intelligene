SELECT count(*) AS violations
FROM core.orders o JOIN core.customers c ON c.customer_id = o.customer_id
WHERE o.order_ts < c.signup_ts;
