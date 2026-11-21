-- Line refund equals the sum of completed refunds; return flags agree with fct_returns
SELECT i.order_item_id FROM mart.fct_order_items i
LEFT JOIN (SELECT order_item_id, coalesce(sum(refund_amount) FILTER (WHERE is_completed), 0) AS refund,
                  bool_or(NOT is_rejected) AS req, bool_or(is_completed) AS comp
           FROM mart.fct_returns GROUP BY order_item_id) r ON r.order_item_id = i.order_item_id
WHERE i.refund_amount_completed <> coalesce(r.refund, 0)
   OR i.has_return_request <> coalesce(r.req, false)
   OR i.has_completed_return <> coalesce(r.comp, false)
   OR i.refund_amount_completed > i.line_total
