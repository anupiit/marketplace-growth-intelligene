-- SUM over agg_daily_kpis additive components equals the KPI summary computed from facts
WITH d AS (SELECT sum(gmv) gmv, sum(nmv) nmv, sum(net_revenue) rev, sum(orders_placed) orders,
                  sum(orders_cancelled) canc, sum(orders_non_cancelled) nc, sum(merchandise_non_cancelled) merch,
                  sum(eligible_sessions) el, sum(converted_sessions) cv, sum(cart_sessions) cart,
                  sum(abandoned_cart_sessions) ab, sum(kept_line_total) kept, sum(gross_margin_amount) mg,
                  sum(return_eligible_lines) re, sum(returned_lines) rr, sum(due_shipments) due,
                  sum(on_time_shipments) ot, sum(delivered_shipments) dl, sum(delivery_days_sum) dd
           FROM mart.agg_daily_kpis),
k AS (SELECT kpi_id, numerator, denominator FROM mart.v_kpi_summary)
SELECT k.kpi_id FROM k, d WHERE
   (k.kpi_id = 'gmv' AND k.numerator <> d.gmv) OR (k.kpi_id = 'nmv' AND k.numerator <> d.nmv)
OR (k.kpi_id = 'net_revenue' AND k.numerator <> d.rev) OR (k.kpi_id = 'order_count' AND k.numerator <> d.orders)
OR (k.kpi_id = 'aov' AND (k.numerator <> d.merch OR k.denominator <> d.nc))
OR (k.kpi_id = 'session_conversion_rate' AND (k.numerator <> d.cv OR k.denominator <> d.el))
OR (k.kpi_id = 'cart_abandonment_rate' AND (k.numerator <> d.ab OR k.denominator <> d.cart))
OR (k.kpi_id = 'gross_margin_rate' AND (k.numerator <> d.mg OR k.denominator <> d.kept))
OR (k.kpi_id = 'cancellation_rate' AND (k.numerator <> d.canc OR k.denominator <> d.orders))
OR (k.kpi_id = 'return_rate' AND (k.numerator <> d.rr OR k.denominator <> d.re))
OR (k.kpi_id = 'on_time_delivery_rate' AND (k.numerator <> d.ot OR k.denominator <> d.due))
OR (k.kpi_id = 'avg_delivery_days' AND (k.numerator <> d.dd OR k.denominator <> d.dl))
