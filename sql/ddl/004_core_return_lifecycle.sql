-- =============================================================================================
-- Phase 5B (additive, idempotent): return lifecycle timestamps. core-2.1.0.
-- 001_core.sql is already applied and is never edited; this file only adds.
--
-- Process (authorization-first, as encoded since Phase 2):
--   requested -> approved | rejected (decision; a rejection needs no physical receipt)
--             -> received (approved returns only) -> refunded
--
-- Existing rows (backfill policy): lifecycle_version = 1 ("legacy"). Their approval, rejection
-- and refund times were never recorded, so approved_ts / rejected_ts / refunded_ts stay NULL
-- (unknown). Nothing is inferred from return_status or from other timestamps.
-- Rows loaded from schema-2.1.0 runs carry lifecycle_version = 2 and a complete lifecycle.
--
-- No new index: the mart reads core.returns in one full pass (sql/marts/33), and the seller-risk
-- lookups go through mart.fct_returns, which is indexed there.
-- Rollback: sql/rollback/004_core_return_lifecycle_down.sql (see docs/DATA_PLATFORM.md, "Database migrations").
-- =============================================================================================
ALTER TABLE core.returns
    ADD COLUMN IF NOT EXISTS approved_ts        TIMESTAMPTZ NULL,
    ADD COLUMN IF NOT EXISTS rejected_ts        TIMESTAMPTZ NULL,
    ADD COLUMN IF NOT EXISTS refunded_ts        TIMESTAMPTZ NULL,
    -- DEFAULT 1 backfills existing rows as legacy in one metadata-only step (PG >= 11) ...
    ADD COLUMN IF NOT EXISTS lifecycle_version  SMALLINT    NOT NULL DEFAULT 1;
-- ... and is then removed, so every future load must state the version explicitly.
ALTER TABLE core.returns ALTER COLUMN lifecycle_version DROP DEFAULT;

ALTER TABLE core.returns
    DROP CONSTRAINT IF EXISTS ck_returns_lifecycle_version,
    DROP CONSTRAINT IF EXISTS ck_returns_legacy_undated,
    DROP CONSTRAINT IF EXISTS ck_returns_decision_exclusive,
    DROP CONSTRAINT IF EXISTS ck_returns_lifecycle_state,
    DROP CONSTRAINT IF EXISTS ck_returns_lifecycle_chronology;

ALTER TABLE core.returns
    ADD CONSTRAINT ck_returns_lifecycle_version CHECK (lifecycle_version IN (1, 2)),
    -- legacy rows: unknown stays unknown (never a guessed timestamp)
    ADD CONSTRAINT ck_returns_legacy_undated CHECK (lifecycle_version = 2
        OR (approved_ts IS NULL AND rejected_ts IS NULL AND refunded_ts IS NULL)),
    ADD CONSTRAINT ck_returns_decision_exclusive CHECK (approved_ts IS NULL OR rejected_ts IS NULL),
    -- full lifecycle: each status has exactly its timestamps. Together with the 001 CHECKs
    -- (received_ts <=> received/refunded, refund_amount <=> refunded) this also gives:
    -- receipt requires approval, a refund requires approval and receipt, a rejection has neither.
    ADD CONSTRAINT ck_returns_lifecycle_state CHECK (lifecycle_version = 1 OR (
            (approved_ts IS NOT NULL) = (return_status IN ('approved', 'received', 'refunded'))
        AND (rejected_ts IS NOT NULL) = (return_status = 'rejected')
        AND (refunded_ts IS NOT NULL) = (return_status = 'refunded'))),
    ADD CONSTRAINT ck_returns_lifecycle_chronology CHECK (
            (approved_ts IS NULL OR approved_ts >= requested_ts)
        AND (rejected_ts IS NULL OR rejected_ts >= requested_ts)
        AND (received_ts IS NULL OR approved_ts IS NULL OR received_ts >= approved_ts)
        AND (refunded_ts IS NULL OR (received_ts IS NOT NULL AND refunded_ts >= received_ts)));

COMMENT ON COLUMN core.returns.lifecycle_version IS
    '1 = legacy row (approval/rejection/refund times unknown, NULL); 2 = full lifecycle timestamps';
COMMENT ON COLUMN core.returns.approved_ts IS 'Approval decision time (authorization before receipt)';
COMMENT ON COLUMN core.returns.rejected_ts IS 'Rejection decision time (no physical receipt)';
COMMENT ON COLUMN core.returns.refunded_ts IS 'Refund issued time (requires approval and receipt)';

INSERT INTO ops.schema_migrations (version) VALUES ('core-2.1.0-return-lifecycle') ON CONFLICT DO NOTHING;
