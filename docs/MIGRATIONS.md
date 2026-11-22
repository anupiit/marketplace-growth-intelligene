# Database Migrations

## Framework

- `sql/ddl/NNN_*.sql` are **idempotent, additive** files. `mgip init-db` and every `mgip load`,
  `transform`, `quality` and `validate` apply them in name order, in one transaction, as `mgip_app`.
- **Version-gated (Phase 5C):** a file that records an `ops.schema_migrations` version runs **once**;
  it is skipped when that version is already recorded. Version-less files (`001_core.sql`) are
  idempotent and re-run. This lets a later migration supersede an earlier one: `005` widens the
  command CHECK that `003` created. Before the fix, re-running `003` after the first `ml_*` pipeline
  run would have failed every later load or transform; a regression test covers it.
- `ops.schema_migrations` records each version.
- An applied file is **never edited**; a change gets a new file.
- Rollback scripts live in `sql/rollback/`. They are never applied automatically.

| File | Version | What |
|---|---|---|
| `001_core.sql` | `core-2.0.0+ops-1` (with 002) | core tables and constraints |
| `002_ops.sql` | | pipeline_runs, data_quality_results, schema_migrations |
| `003_ops_phase4.sql` | `ops-2-phase4` | transform and quality commands in ops |
| `004_core_return_lifecycle.sql` | `core-2.1.0-return-lifecycle` | return lifecycle (Phase 5B) |
| `005_ml_registry.sql` | `ml-1-seller-risk-registry` | ML registry tables in mart; `ml_train` / `ml_predict` commands in ops (Phase 5C) |

## 004: return lifecycle

**Changes:**
- Adds `approved_ts`, `rejected_ts`, `refunded_ts` (NULL) and `lifecycle_version SMALLINT NOT NULL`
  to `core.returns`. The columns are appended, matching the Parquet contract order.
- Adds five CHECK constraints (see [RETURN_LIFECYCLE.md](RETURN_LIFECYCLE.md)).
- Adds no index: core.returns is read in full passes, and the risk lookups use `mart.fct_returns`
  (indexed on `order_item_id`).

**Backfill policy:**
- `ADD COLUMN … DEFAULT 1` sets every existing row to `lifecycle_version = 1` in a metadata-only
  step. The default is then dropped, so every later load must state the version.
- The three timestamps stay **NULL** for existing rows. Their real values were never recorded and
  are not inferred.
- Primary keys, existing values and row counts are untouched (verified on FULL by an MD5 over every
  original column).

**Recovery:**
- **Down:** run `sql/rollback/004_core_return_lifecycle_down.sql` in a transaction as `mgip_app`.
  - It refuses while any `lifecycle_version = 2` row exists, because dropping the columns would
    destroy recorded timestamps.
  - Before rolling back a database with full-lifecycle rows, restore the pre-migration dump or
    reload a schema-2.0.0 run, then run the script.
  - Afterwards, use the `phase-5a-approved` code. `mgip load` from Phase 5B code re-applies 004.
- **Full restore:** the Phase 5A freeze in `../mgip_freeze_phase5a/` holds `marketplace_phase5a.dump`
  (`pg_dump -Fc`, checksums in `SHA256SUMS`).

  ```
  docker cp marketplace_phase5a.dump mgip-postgres:/tmp/ && docker exec mgip-postgres pg_restore -U postgres -d marketplace --clean --if-exists /tmp/marketplace_phase5a.dump
  ```

  Run this as the superuser, never as an app role.

**Tests:** `tests/integration/test_return_lifecycle_db.py`
- clean database: all files on empty core and ops, inside a rolled-back transaction;
- down → up on loaded data with row and key preservation, plus idempotent re-application;
- rollback refusal;
- 11 invalid lifecycle rows rejected by PostgreSQL.

## Loader and contract versions

- `mgip.generation.schema.CONTRACTS` keeps every supported Parquet contract: `2.1.0` (current) and
  `2.0.0`.
- The reader verifies a run against **its own** manifest version, then upgrades it additively
  (`upgrade_table`).
- The loader's Arrow → PostgreSQL mapping check then compares the current contract with the
  migrated table.
- The config hash of 2.0.0 runs still verifies: unset blocks added later are left out of the
  fingerprint.
