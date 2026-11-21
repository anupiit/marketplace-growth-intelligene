# Validation & PostgreSQL Loading (Phase 3)

```powershell
docker compose up -d --wait              # PostgreSQL 16 on POSTGRES_PORT (5433 here; 5432 was taken)
mgip healthcheck                         # roles, schemas, read-only enforcement
mgip init-db                             # idempotent core + ops DDL (load also applies it)
mgip validate --run-id full_s42_a        # -> data/processed/<run_id>/validation_report.json + ops rows
mgip load     --run-id full_s42_a        # refuses to run without a passing report for the same fingerprint
pytest -m integration                    # integration tests (separate database: POSTGRES_TEST_DB)
```

## Flow

```
data/raw/<run_id>/            mgip validate                         mgip load
  manifest.json  ─────► SHA-256 of every file ─► exact Arrow schema ─► gate: passing report, same fingerprint
  *.parquet             (stop on mismatch)       pandera + 191 Phase 2   re-verify SHA-256, apply DDL,
  config_snapshot.json                           checks + DB-parity      Arrow->PG type check
                                                 ─► validation_report    ONE transaction:
                                                    ops.pipeline_runs      TRUNCATE core.* (all 11)
                                                    ops.data_quality_*     COPY 11 tables in FK order
                                                                           row counts == manifest
                                                                           sql/quality/core assertions
                                                                         COMMIT, ANALYZE, mark succeeded
                                                                         (any failure: ROLLBACK, mark failed)
```

## Validation (`mgip.validation`)

| Family | What | Severity |
|---|---|---|
| integrity | manifest keys, supported schema version (2.1.0 current, 2.0.0 legacy; a run is checked against its own contract, then upgraded, see [MIGRATIONS.md](MIGRATIONS.md)), SHA-256 of 11 tables + 3 truth files, fingerprint, row counts, exact Parquet schema (names, order, Arrow types, nullability) | error. Nothing is parsed if this fails |
| config | snapshot hash = manifest `config_hash`; KPI shared definitions and attribution rules unchanged since generation | error |
| schema | pandera: nullability, PK uniqueness, value domains (from the KPI catalog and the run's own config), ranges, money ≥ / > 0 | error |
| primary_key … reviews | the Phase 2 checks, re-run on the typed files | error |
| attribution distribution, seller_quality | expected rates, correlations | warning (reported, doesn't block) |
| db_parity | DDL rules not covered above (bounce = 1 page, unique (order, product), cost ≤ price, …) so COPY can't fail on a validated run | error |

Check families fail closed: if corrupted data makes a family impossible to evaluate, that's an error.
Nothing is ever repaired.

**Typed reads.** PyArrow is the source of truth. The pandas view keeps nullable ids as `Int64` (never
float64), money as `ArrowDtype(decimal128(12,2))` and timestamps as `datetime64[us, UTC]`. Cents are
computed with Arrow decimal arithmetic, so no value goes through a float.

## Loading (`mgip.db`, `mgip.pipeline`)

- **Type mapping** (`mgip.db.copy.compatible_pg_types`): int16→smallint+, int32→integer/bigint, int64→bigint,
  decimal(p,s)→numeric(p,s) exactly, string→text, bool→boolean, timestamp[us,UTC]→timestamptz, date32→date.
  Nullability must match the DDL. The live columns are checked before every load.
- **COPY**: per record batch (200k rows), PyArrow C++ CSV writer, `FORMAT csv`. All non-NULL values are
  quoted and NULL is the unquoted empty field. UTC timestamps are written as naive UTC wall time under
  `SET LOCAL TimeZone='UTC'` (20× faster than PyArrow's tz formatting; non-UTC zones are rejected).
- **Idempotency**: every load replaces `core` (TRUNCATE + COPY in the same transaction). Reloading a run
  yields byte-identical table content, and the replaced run is recorded in `ops.pipeline_runs.details`.

## DDL highlights (`sql/ddl/001_core.sql`)

11 PKs, 18 FKs (3 composite), 5 UNIQUE, 55 CHECK, 36 indexes. Composite FKs:
`order_items(product_id, seller_id) → products`, `reviews(product_id, seller_id) → products`,
`reviews(order_item_id, product_id, seller_id) → order_items` (MATCH SIMPLE, so unverified reviews skip it).
Partial unique indexes enforce one final (non-failed) payment per order and one review per purchased line.
`UNIQUE (order_id, seller_id)` on shipments. Deletion: CASCADE only for owned parts of an order,
SET NULL for `sessions.customer_id` (anonymization), RESTRICT elsewhere.

Cross-table rules are asserted by `sql/quality/core/*.sql` inside the load transaction: order totals vs
lines, shipments ↔ (order, seller) pairs, verified reviewer = buyer and review after delivery, returns after
delivery, final payment = total, no bot-session orders, product listed before ordered, order after signup.

## Security

Roles are unchanged. `core` and `ops` are owned by `mgip_app` with no grants to consumers. `mgip_bi` and
`mgip_agent` have USAGE on `mart` only, default read-only transactions, and (agent) a statement timeout.
Integration tests verify the denials. Errors are sanitized before they are persisted or logged.

## Known limitations

- COPY throughput through Docker Desktop's port forwarding on Windows is ~30k rows/s for `sessions`. The
  FULL load takes ~2 min, dominated by `sessions` (2.44M rows). Dropping and re-creating FKs/indexes inside the
  transaction, or binary COPY, are possible optimizations that haven't been done.
- DDL uses `CREATE ... IF NOT EXISTS`. Changing a table's definition later requires a migration (none exists yet).
- A load replaces the whole `core` dataset. Incremental loads are out of scope.
- Domain CHECK lists in the DDL mirror the current config. Adding a new channel or reason value needs a DDL change.
