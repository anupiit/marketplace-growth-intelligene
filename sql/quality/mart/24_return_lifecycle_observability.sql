-- Phase 5B. Offending rows:
--  (1) fct_returns lifecycle copies core exactly, follows the state/chronology rules, and no
--      lifecycle event lies after the data-end snapshot;
--  (2) seller_risk_rule_tiers.seller_fault_return_lines equals an independent recount: seller-fault
--      returns requested before T and not rejected before T (rejected_ts for lifecycle_version 2;
--      legacy version 1 rows: final status only at the data-end snapshot).
SELECT 'fct_returns' AS check_name, f.return_id AS k1, NULL::date AS k2
FROM mart.fct_returns f
JOIN core.returns c USING (return_id)
CROSS JOIN mart.kpi_params p
WHERE f.approved_ts IS DISTINCT FROM c.approved_ts
   OR f.rejected_ts IS DISTINCT FROM c.rejected_ts
   OR f.refunded_ts IS DISTINCT FROM c.refunded_ts
   OR f.lifecycle_version <> c.lifecycle_version
   OR greatest(f.requested_ts, f.approved_ts, f.rejected_ts, f.received_ts, f.refunded_ts) > p.snapshot_ts
   OR (f.lifecycle_version = 2 AND (
          (f.approved_ts IS NOT NULL) <> (f.return_status IN ('approved', 'received', 'refunded'))
       OR (f.rejected_ts IS NOT NULL) <> f.is_rejected
       OR (f.refunded_ts IS NOT NULL) <> (f.return_status = 'refunded')
       OR f.approved_ts < f.requested_ts OR f.rejected_ts < f.requested_ts
       OR f.received_ts < f.approved_ts OR f.refunded_ts < f.received_ts))
   OR (f.lifecycle_version = 1 AND (f.approved_ts IS NOT NULL OR f.rejected_ts IS NOT NULL
                                    OR f.refunded_ts IS NOT NULL))
UNION ALL
SELECT 'tier_fault_returns', t.seller_id, t.snapshot_date
FROM mart.seller_risk_rule_tiers t
CROSS JOIN mart.kpi_params p
WHERE t.seller_fault_return_lines <> (
    SELECT count(DISTINCT i.order_item_id)
    FROM mart.fct_order_items i
    JOIN mart.fct_returns r ON r.order_item_id = i.order_item_id
    WHERE i.seller_id = t.seller_id AND i.order_ts >= t.window_start AND i.order_ts < t.window_end
      AND r.is_seller_fault AND r.requested_ts < t.snapshot_date
      AND ((r.lifecycle_version = 2 AND (r.rejected_ts IS NULL OR r.rejected_ts >= t.snapshot_date))
        OR (r.lifecycle_version = 1 AND (t.snapshot_date < p.snapshot_date OR NOT r.is_rejected))))
