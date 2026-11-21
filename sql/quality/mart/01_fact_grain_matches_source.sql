-- Each fact/dimension has exactly the rows of its source grain (no fanout, no loss)
SELECT f.fact, f.mart_rows, f.source_rows FROM (
    SELECT 'fct_orders' AS fact, (SELECT count(*) FROM mart.fct_orders) AS mart_rows, (SELECT count(*) FROM core.orders) AS source_rows
    UNION ALL SELECT 'fct_order_items', (SELECT count(*) FROM mart.fct_order_items), (SELECT count(*) FROM core.order_items)
    UNION ALL SELECT 'fct_sessions', (SELECT count(*) FROM mart.fct_sessions), (SELECT count(*) FROM core.sessions)
    UNION ALL SELECT 'fct_shipments', (SELECT count(*) FROM mart.fct_shipments), (SELECT count(*) FROM core.shipments)
    UNION ALL SELECT 'fct_returns', (SELECT count(*) FROM mart.fct_returns), (SELECT count(*) FROM core.returns)
    UNION ALL SELECT 'fct_reviews', (SELECT count(*) FROM mart.fct_reviews), (SELECT count(*) FROM core.reviews)
    UNION ALL SELECT 'dim_customer', (SELECT count(*) FROM mart.dim_customer), (SELECT count(*) FROM core.customers)
    UNION ALL SELECT 'dim_seller', (SELECT count(*) FROM mart.dim_seller), (SELECT count(*) FROM core.sellers)
    UNION ALL SELECT 'dim_product', (SELECT count(*) FROM mart.dim_product), (SELECT count(*) FROM core.products)
) f WHERE f.mart_rows <> f.source_rows
