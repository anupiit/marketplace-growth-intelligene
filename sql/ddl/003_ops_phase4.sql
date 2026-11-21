-- Phase 4 (additive, idempotent): allow the transform and quality commands in ops.pipeline_runs.
-- Core constraints are untouched.
ALTER TABLE ops.pipeline_runs DROP CONSTRAINT IF EXISTS ck_pipeline_runs_command;
ALTER TABLE ops.pipeline_runs ADD CONSTRAINT ck_pipeline_runs_command
    CHECK (command IN ('validate', 'load', 'transform', 'quality'));

INSERT INTO ops.schema_migrations (version) VALUES ('ops-2-phase4') ON CONFLICT DO NOTHING;
