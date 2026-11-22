-- =============================================================================================
-- Seller-risk ML parameters (Phase 5C). One row, inserted by the transform from
-- config/seller_risk_ml.yaml right after this file runs. The approved risk policy itself
-- (window, 20-line minimum, thresholds) stays in mart.kpi_params / mart.seller_risk_thresholds.
-- =============================================================================================
DROP TABLE IF EXISTS mart.ml_params CASCADE;
CREATE TABLE mart.ml_params (
    singleton                          BOOLEAN   NOT NULL DEFAULT true,
    config_version                     INTEGER   NOT NULL,
    feature_schema_version             TEXT      NOT NULL,
    horizon_snapshots                  INTEGER   NOT NULL,   -- monthly snapshots after T (3 = 89-92 days)
    population_states                  TEXT[]    NOT NULL,   -- states at T that form the population
    negatives_require_all_classified   BOOLEAN   NOT NULL,
    feature_window_days                INTEGER   NOT NULL,   -- [T - window, T)
    trend_recent_days                  INTEGER   NOT NULL,
    CONSTRAINT pk_ml_params PRIMARY KEY (singleton),
    CONSTRAINT ck_ml_params_singleton CHECK (singleton),
    CONSTRAINT ck_ml_params_values CHECK (horizon_snapshots >= 1 AND feature_window_days > 0
        AND trend_recent_days > 0 AND 2 * trend_recent_days <= feature_window_days)
);
