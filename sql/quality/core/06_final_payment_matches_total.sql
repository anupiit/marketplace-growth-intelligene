-- Each order: exactly one final (non-failed) payment equal to the order total,
-- except orders cancelled for payment_failed, which have none
SELECT count(*) AS violations
FROM core.orders o
LEFT JOIN core.payments p ON p.order_id = o.order_id AND p.payment_status <> 'failed'
WHERE (o.cancellation_reason = 'payment_failed' AND p.payment_id IS NOT NULL)
   OR (o.cancellation_reason IS DISTINCT FROM 'payment_failed' AND (p.payment_id IS NULL OR p.amount <> o.total_amount));
