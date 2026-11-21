-- dim_date is gap-free between its min and max and covers every fact date
SELECT d.date_key FROM (
    SELECT generate_series(min(date_key), max(date_key), interval '1 day')::date AS date_key FROM mart.dim_date
) d LEFT JOIN mart.dim_date x USING (date_key) WHERE x.date_key IS NULL
UNION ALL
SELECT s.promised_delivery_date FROM mart.fct_shipments s LEFT JOIN mart.dim_date x ON x.date_key = s.promised_delivery_date WHERE x.date_key IS NULL
