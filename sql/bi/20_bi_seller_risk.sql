-- =============================================================================================
-- Power BI presentation views (Phase 6). Joins of approved outputs ONLY; no new definitions.
--   * Rule-based risk: mart.seller_risk_rule_tiers (approved policy, point-in-time).
--   * ML risk: mart.ml_predictions of the SELECTED model of the LATEST training run
--     (mart.ml_training_runs.selected_model_version). A probability is a SYNTHETIC risk estimate of
--     entering the approved high tier within the next 3 monthly snapshots, not a guarantee.
--   * Only sellers that are low/medium at T are in the model population; others are shown as
--     "not scored" with the reason, never as probability 0.
-- =============================================================================================

-- The model whose predictions are shown (one row)
DROP VIEW IF EXISTS mart.bi_ml_model_current CASCADE;
CREATE VIEW mart.bi_ml_model_current AS
SELECT r.training_run_id, r.created_at AS trained_at, r.selected_model_version AS model_version,
       v.model_name, v.decision_threshold, v.calibration, r.feature_set_id, r.random_seed,
       fs.dataset_run_id AS trained_on_run,
       fs.dataset_run_id = k.run_id AS is_current_data,     -- false: predictions are not shown as current
       r.train_first, r.train_last, r.validation_first, r.validation_last, r.test_first, r.test_last,
       r.target_definition
FROM mart.ml_training_runs r
JOIN mart.ml_model_versions v ON v.model_version = r.selected_model_version
JOIN mart.ml_feature_sets fs ON fs.feature_set_id = r.feature_set_id
CROSS JOIN mart.kpi_params k
ORDER BY r.created_at DESC
LIMIT 1;

-- GRAIN: seller x snapshot (selected model only, trained on the loaded dataset run): risk history
DROP VIEW IF EXISTS mart.bi_ml_predictions CASCADE;
CREATE VIEW mart.bi_ml_predictions AS
SELECT p.seller_id, p.snapshot_date, p.model_version, p.feature_set_id, p.split,
       p.probability, p.predicted_high_risk, p.label AS observed_label, m.decision_threshold
FROM mart.ml_predictions p
JOIN mart.bi_ml_model_current m ON m.model_version = p.model_version AND m.is_current_data;

-- GRAIN: seller (one row each) at the data-end snapshot: rule tier, ML estimate, model inputs
DROP VIEW IF EXISTS mart.bi_seller_risk_latest CASCADE;
CREATE VIEW mart.bi_seller_risk_latest AS
SELECT
    t.seller_id,
    t.snapshot_date,
    t.window_start                                   AS rule_window_start,
    t.window_end                                     AS rule_window_end,
    t.lines                                          AS rule_window_lines,
    t.defect_lines,                                  -- component counts: Power BI pools ratios
    t.seller_fault_cancel_lines,                     -- (sum of numerators / sum of lines), never
    t.late_handling_lines,                           -- an average of per-seller rates
    t.seller_fault_return_lines,
    t.risk_tier,
    t.risk_tier <> 'insufficient_data'               AS has_sufficient_data,
    t.seller_defect_rate,
    t.seller_cancellation_rate,
    t.late_handling_rate,
    t.seller_fault_return_rate,
    t.avg_verified_rating,
    t.verified_reviews,
    array_to_string(t.breached_high, ', ')           AS breached_high,
    array_to_string(t.breached_medium, ', ')         AS breached_medium,
    CASE WHEN shown THEN p.probability END           AS ml_probability,
    CASE WHEN shown THEN p.predicted_high_risk END   AS ml_flagged,
    CASE WHEN shown THEN 'scored'
         WHEN m.model_version IS NULL THEN 'not scored: no trained model'
         WHEN NOT m.is_current_data THEN 'not scored: model trained on another dataset run'
         WHEN p.probability IS NOT NULL THEN 'prediction withdrawn: tier changed since scoring'
         WHEN t.risk_tier = 'high' THEN 'not scored: already high (continuation is a separate task)'
         WHEN t.risk_tier = 'insufficient_data' THEN 'not scored: fewer than 20 lines in the rule window'
         ELSE 'not scored' END                       AS ml_status,
    m.model_version,
    m.decision_threshold,
    f.lines_90d, f.gmv_90d, f.fault_return_rate, f.avg_handling_hours, f.avg_rating,
    f.late_handling_rate                             AS recent_late_handling_rate,
    f.fault_cancel_rate, f.negative_review_share, f.return_request_rate, f.on_time_rate,
    f.avg_delivery_days, f.volume_trend, f.main_top_category, f.tenure_days
FROM mart.seller_risk_rule_tiers t
CROSS JOIN mart.kpi_params k
LEFT JOIN mart.bi_ml_model_current m ON true   -- no trained model yet: rule tiers still shown
LEFT JOIN mart.ml_predictions p
       ON p.seller_id = t.seller_id AND p.snapshot_date = t.snapshot_date AND p.model_version = m.model_version
LEFT JOIN mart.ml_seller_features f ON f.seller_id = t.seller_id AND f.snapshot_date = t.snapshot_date
-- A stored probability is shown only if the model was trained on the loaded dataset run AND the seller is
-- still in the model population (low/medium) at the snapshot; otherwise it is never presented as current.
CROSS JOIN LATERAL (SELECT p.probability IS NOT NULL AND coalesce(m.is_current_data, false)
                           AND t.risk_tier IN ('low', 'medium') AS shown) g
WHERE t.snapshot_date = k.snapshot_date;
