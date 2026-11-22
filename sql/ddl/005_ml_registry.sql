-- =============================================================================================
-- Phase 5C (additive, idempotent): seller-risk ML registry. ml-1.
-- Persistent tables written only by `mgip ml train` / `mgip ml predict` (as mgip_app). They live
-- in mart, so the existing default privileges give mgip_bi and mgip_agent SELECT only (no write,
-- and still no access to core or ops). The transform never drops them: it only rebuilds the
-- objects its own sql/marts files define. No FK points at transform-rebuilt tables (a rebuild
-- would drop such constraints); traceability is by content-hashed feature_set_id instead.
-- Approved KPI objects are untouched.
-- =============================================================================================
CREATE TABLE IF NOT EXISTS mart.ml_feature_sets (
    feature_set_id           TEXT          NOT NULL,   -- sha256 of schema version + feature/label content
    created_at               TIMESTAMPTZ   NOT NULL DEFAULT now(),
    dataset_run_id           TEXT          NOT NULL,   -- core run (manifest run_id)
    transform_pipeline_run   BIGINT        NULL,       -- ops.pipeline_runs id of the transform
    feature_schema_version   TEXT          NOT NULL,
    feature_columns          TEXT[]        NOT NULL,
    row_count                INTEGER       NOT NULL,
    features_md5             TEXT          NOT NULL,
    labels_md5               TEXT          NOT NULL,
    CONSTRAINT pk_ml_feature_sets PRIMARY KEY (feature_set_id)
);

CREATE TABLE IF NOT EXISTS mart.ml_training_runs (
    training_run_id          TEXT          NOT NULL,   -- deterministic: feature set + config + seed
    feature_set_id           TEXT          NOT NULL,
    created_at               TIMESTAMPTZ   NOT NULL DEFAULT now(),
    ml_config_hash           TEXT          NOT NULL,
    random_seed              INTEGER       NOT NULL,
    target_definition        TEXT          NOT NULL,
    train_first              DATE          NOT NULL,
    train_last               DATE          NOT NULL,
    validation_first         DATE          NOT NULL,
    validation_last          DATE          NOT NULL,
    test_first               DATE          NOT NULL,
    test_last                DATE          NOT NULL,
    split_summary            JSONB         NOT NULL,   -- examples / positives / sellers per split
    library_versions         JSONB         NOT NULL,
    seconds                  JSONB         NOT NULL,
    selected_model_version   TEXT          NULL,
    CONSTRAINT pk_ml_training_runs PRIMARY KEY (training_run_id),
    CONSTRAINT fk_mtr_feature_set FOREIGN KEY (feature_set_id) REFERENCES mart.ml_feature_sets (feature_set_id)
);

CREATE TABLE IF NOT EXISTS mart.ml_model_versions (
    model_version            TEXT          NOT NULL,
    training_run_id          TEXT          NOT NULL,
    model_name               TEXT          NOT NULL,
    is_selected              BOOLEAN       NOT NULL,
    params                   JSONB         NOT NULL,   -- chosen hyperparameters + full sklearn params
    calibration              TEXT          NOT NULL,
    decision_threshold       NUMERIC       NOT NULL,   -- chosen on validation (max F1)
    artifact_path            TEXT          NOT NULL,   -- relative to the repository root
    artifact_sha256          TEXT          NOT NULL,
    created_at               TIMESTAMPTZ   NOT NULL DEFAULT now(),
    CONSTRAINT pk_ml_model_versions PRIMARY KEY (model_version),
    CONSTRAINT fk_mmv_run FOREIGN KEY (training_run_id) REFERENCES mart.ml_training_runs (training_run_id),
    CONSTRAINT ck_mmv_name CHECK (model_name IN ('logistic_regression', 'random_forest')),
    CONSTRAINT ck_mmv_threshold CHECK (decision_threshold >= 0 AND decision_threshold <= 1)
);

CREATE TABLE IF NOT EXISTS mart.ml_evaluation_metrics (
    training_run_id          TEXT          NOT NULL,
    scorer                   TEXT          NOT NULL,   -- model name or baseline name
    split                    TEXT          NOT NULL,
    metric                   TEXT          NOT NULL,
    value                    NUMERIC       NULL,       -- NULL when undefined (e.g. precision with 0 flagged)
    CONSTRAINT pk_ml_evaluation_metrics PRIMARY KEY (training_run_id, scorer, split, metric),
    CONSTRAINT fk_mem_run FOREIGN KEY (training_run_id) REFERENCES mart.ml_training_runs (training_run_id),
    CONSTRAINT ck_mem_split CHECK (split IN ('validation', 'test'))
);

CREATE TABLE IF NOT EXISTS mart.ml_predictions (
    model_version            TEXT          NOT NULL,
    feature_set_id           TEXT          NOT NULL,
    seller_id                BIGINT        NOT NULL,
    snapshot_date            DATE          NOT NULL,
    split                    TEXT          NOT NULL,   -- train | validation | test | gap | unlabeled_period
    probability              NUMERIC       NOT NULL,   -- calibrated risk estimate, not a guarantee
    predicted_high_risk      BOOLEAN       NOT NULL,   -- probability >= the model's decision threshold
    label                    SMALLINT      NULL,       -- observed outcome where mature, else NULL
    created_at               TIMESTAMPTZ   NOT NULL DEFAULT now(),
    CONSTRAINT pk_ml_predictions PRIMARY KEY (model_version, seller_id, snapshot_date),
    CONSTRAINT fk_mp_model FOREIGN KEY (model_version) REFERENCES mart.ml_model_versions (model_version),
    CONSTRAINT fk_mp_feature_set FOREIGN KEY (feature_set_id) REFERENCES mart.ml_feature_sets (feature_set_id),
    CONSTRAINT ck_mp_probability CHECK (probability >= 0 AND probability <= 1),
    CONSTRAINT ck_mp_split CHECK (split IN ('train', 'validation', 'test', 'gap', 'unlabeled_period'))
);
CREATE INDEX IF NOT EXISTS ix_mp_snapshot ON mart.ml_predictions (snapshot_date, model_version);

COMMENT ON TABLE mart.ml_predictions IS
    'SYNTHETIC seller-risk estimates: P(enter the approved high tier within the next 3 monthly snapshots | not high at T). Risk estimates, not guarantees.';

-- ops: allow the ML commands in pipeline_runs (consumers still have no access to ops)
ALTER TABLE ops.pipeline_runs DROP CONSTRAINT IF EXISTS ck_pipeline_runs_command;
ALTER TABLE ops.pipeline_runs ADD CONSTRAINT ck_pipeline_runs_command
    CHECK (command IN ('validate', 'load', 'transform', 'quality', 'ml_train', 'ml_predict'));

INSERT INTO ops.schema_migrations (version) VALUES ('ml-1-seller-risk-registry') ON CONFLICT DO NOTHING;
