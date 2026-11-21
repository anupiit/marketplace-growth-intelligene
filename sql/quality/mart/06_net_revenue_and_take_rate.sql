-- net_revenue = SUM(nmv_line * dim_product.commission_rate); take_rate = net_revenue / nmv
WITH x AS (
    SELECT sum(i.nmv_amount * p.commission_rate) AS rev_from_dim, sum(i.net_revenue_amount) AS rev,
           sum(i.nmv_amount) AS nmv
    FROM mart.fct_order_items i JOIN mart.dim_product p ON p.product_id = i.product_id
),
s AS (SELECT value FROM mart.v_kpi_summary WHERE kpi_id = 'take_rate')
SELECT x.rev, x.rev_from_dim, s.value FROM x, s
WHERE x.rev <> x.rev_from_dim OR s.value IS DISTINCT FROM (x.rev / NULLIF(x.nmv, 0))
