-- GMV and NMV totals reconcile straight to core (refunds aggregated separately: no fanout)
WITH p AS (SELECT * FROM mart.kpi_params),
core_gmv AS (SELECT sum(quantity * unit_price) AS gmv FROM core.order_items),
core_lines AS (
    SELECT sum(i.line_total) AS merch FROM core.order_items i JOIN core.orders o ON o.order_id = i.order_id
    WHERE o.order_status <> 'cancelled'
),
core_refunds AS (
    SELECT coalesce(sum(r.refund_amount), 0) AS refunds
    FROM core.returns r
    JOIN core.order_items i ON i.order_item_id = r.order_item_id
    JOIN core.orders o ON o.order_id = i.order_id
    CROSS JOIN p
    WHERE r.return_status = ANY (p.completed_return_statuses) AND o.order_status <> 'cancelled'
),
m AS (SELECT sum(gmv) AS gmv, sum(nmv) AS nmv FROM mart.fct_orders)
SELECT m.gmv, core_gmv.gmv, m.nmv, core_lines.merch - core_refunds.refunds AS core_nmv
FROM m, core_gmv, core_lines, core_refunds
WHERE m.gmv <> core_gmv.gmv OR m.nmv <> core_lines.merch - core_refunds.refunds
