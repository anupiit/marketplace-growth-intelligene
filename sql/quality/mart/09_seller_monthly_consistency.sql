-- Seller-month aggregates add back up to the facts (no double counting across sellers or months)
WITH p AS (SELECT * FROM mart.kpi_params),
a AS (SELECT sum(lines) l, sum(gmv) g, sum(nmv) n, sum(defect_lines) d, sum(due_shipments) du,
             sum(on_time_shipments) ot, sum(verified_reviews) rv, sum(returned_lines) rr FROM mart.agg_seller_monthly),
f AS (SELECT count(*) l, sum(gross_value) g, sum(nmv_amount) n, count(*) FILTER (WHERE is_defect) d,
             count(*) FILTER (WHERE is_return_mature AND has_return_request) rr
      FROM mart.fct_order_items i, p WHERE i.order_ts >= p.window_start_date AND i.order_ts < p.snapshot_ts),
s AS (SELECT count(*) FILTER (WHERE is_due) du, count(*) FILTER (WHERE is_on_time) ot
      FROM mart.fct_shipments s, p WHERE s.promised_delivery_date >= p.window_start_date AND s.promised_delivery_date < p.snapshot_date),
r AS (SELECT count(*) rv FROM mart.fct_reviews v, p WHERE v.verified_purchase AND v.review_ts < p.snapshot_ts)
SELECT a.l, f.l FROM a, f, s, r
WHERE a.l <> f.l OR a.g <> f.g OR a.n <> f.n OR a.d <> f.d OR a.rr <> f.rr OR a.du <> s.du OR a.ot <> s.ot OR a.rv <> r.rv
