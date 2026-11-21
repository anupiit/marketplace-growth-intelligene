-- =============================================================================================
-- ops schema: pipeline monitoring. Written by mgip_app only; no consumer role has access.
-- =============================================================================================

CREATE TABLE IF NOT EXISTS ops.schema_migrations (
    version     TEXT         NOT NULL,
    applied_at  TIMESTAMPTZ  NOT NULL DEFAULT now(),
    CONSTRAINT pk_schema_migrations PRIMARY KEY (version)
);

-- One row per pipeline command execution (validate, load). Status moves running -> succeeded | failed.
CREATE TABLE IF NOT EXISTS ops.pipeline_runs (
    pipeline_run_id      BIGINT GENERATED ALWAYS AS IDENTITY,
    run_id               TEXT          NOT NULL,           -- dataset run (data/raw/<run_id>)
    command              TEXT          NOT NULL,
    profile              TEXT          NULL,
    seed                 BIGINT        NULL,
    dataset_fingerprint  TEXT          NULL,
    status               TEXT          NOT NULL,
    started_at           TIMESTAMPTZ   NOT NULL DEFAULT now(),
    completed_at         TIMESTAMPTZ   NULL,
    duration_seconds     NUMERIC(12,3) NULL,
    rows_loaded          BIGINT        NULL,
    row_counts           JSONB         NULL,
    details              JSONB         NULL,
    error_message        TEXT          NULL,
    CONSTRAINT pk_pipeline_runs PRIMARY KEY (pipeline_run_id),
    CONSTRAINT ck_pipeline_runs_command CHECK (command IN ('validate', 'load')),
    CONSTRAINT ck_pipeline_runs_status CHECK (status IN ('running', 'succeeded', 'failed')),
    -- A finished run has a completion time; a failed run has an error; a running run has neither
    CONSTRAINT ck_pipeline_runs_completed CHECK ((status = 'running') = (completed_at IS NULL)),
    CONSTRAINT ck_pipeline_runs_error CHECK ((status = 'failed') = (error_message IS NOT NULL)),
    CONSTRAINT ck_pipeline_runs_rows CHECK (rows_loaded IS NULL OR rows_loaded >= 0)
);
CREATE INDEX IF NOT EXISTS ix_pipeline_runs_run ON ops.pipeline_runs (run_id, started_at);

CREATE TABLE IF NOT EXISTS ops.data_quality_results (
    result_id        BIGINT GENERATED ALWAYS AS IDENTITY,
    pipeline_run_id  BIGINT       NOT NULL,
    check_family     TEXT         NOT NULL,
    check_name       TEXT         NOT NULL,
    severity         TEXT         NOT NULL,
    passed           BOOLEAN      NOT NULL,
    violations       BIGINT       NOT NULL,
    detail           TEXT         NULL,
    checked_at       TIMESTAMPTZ  NOT NULL DEFAULT now(),
    CONSTRAINT pk_data_quality_results PRIMARY KEY (result_id),
    CONSTRAINT fk_dq_pipeline_run FOREIGN KEY (pipeline_run_id)
        REFERENCES ops.pipeline_runs (pipeline_run_id) ON DELETE CASCADE,
    CONSTRAINT ck_dq_severity CHECK (severity IN ('error', 'warning')),
    CONSTRAINT ck_dq_violations CHECK (violations >= 0),
    CONSTRAINT ck_dq_passed CHECK (passed = (violations = 0))
);
CREATE INDEX IF NOT EXISTS ix_dq_pipeline_run ON ops.data_quality_results (pipeline_run_id);

INSERT INTO ops.schema_migrations (version) VALUES ('core-2.0.0+ops-1') ON CONFLICT DO NOTHING;
