-- on_time implies delivered on/before the promise; due matches the KPI definition; UTC dates
SELECT s.shipment_id FROM mart.fct_shipments s CROSS JOIN mart.kpi_params p
WHERE (s.is_on_time AND NOT (s.is_delivered AND s.delivered_date <= s.promised_delivery_date))
   OR s.is_due <> (s.is_delivered OR s.promised_delivery_date < p.snapshot_date)
   OR (s.is_delivered AND (s.delivery_days IS NULL OR s.delivery_days < 0))
   OR (NOT s.is_delivered AND s.delivery_days IS NOT NULL)
   OR s.delivered_date <> (s.delivered_ts AT TIME ZONE 'UTC')::date
