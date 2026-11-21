-- =============================================================================================
-- Rollback of sql/ddl/004_core_return_lifecycle.sql (core-2.1.0 -> core-2.0.0).
-- NOT applied automatically (it lives outside sql/ddl). Run it manually as mgip_app, in a
-- transaction, and only when the loaded data is legacy-only. Refuses to run while any
-- full-lifecycle row exists, because dropping the columns would destroy recorded timestamps.
-- For a database with lifecycle_version = 2 rows, the safe recovery is instead:
--   restore the pre-migration pg_dump, or reload a schema-2.0.0 run (mgip load), then run this.
-- The mart must be rebuilt afterwards with the Phase 5A code (mgip transform), since the
-- Phase 5B mart reads the new columns.
-- Note: mgip load / init-db re-apply sql/ddl, which would re-add the columns. Use the Phase 5A
-- code base (git tag phase-5a-approved) after a rollback.
-- =============================================================================================
DO $$
BEGIN
    IF EXISTS (SELECT 1 FROM information_schema.columns
               WHERE table_schema = 'core' AND table_name = 'returns' AND column_name = 'lifecycle_version')
       AND EXISTS (SELECT 1 FROM core.returns WHERE lifecycle_version = 2) THEN
        RAISE EXCEPTION 'core.returns holds full-lifecycle rows; restore the dump or reload a 2.0.0 run first';
    END IF;
END $$;

ALTER TABLE core.returns
    DROP CONSTRAINT IF EXISTS ck_returns_lifecycle_version,
    DROP CONSTRAINT IF EXISTS ck_returns_legacy_undated,
    DROP CONSTRAINT IF EXISTS ck_returns_decision_exclusive,
    DROP CONSTRAINT IF EXISTS ck_returns_lifecycle_state,
    DROP CONSTRAINT IF EXISTS ck_returns_lifecycle_chronology,
    DROP COLUMN IF EXISTS approved_ts,
    DROP COLUMN IF EXISTS rejected_ts,
    DROP COLUMN IF EXISTS refunded_ts,
    DROP COLUMN IF EXISTS lifecycle_version;

DELETE FROM ops.schema_migrations WHERE version = 'core-2.1.0-return-lifecycle';
