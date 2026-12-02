# Data platform

> All data in MGIP is **synthetic**. Patterns come from the generator's documented assumptions
> ([config/data_generation.yaml](../config/data_generation.yaml)). Correlations, KPI levels and
> model performance measured on it describe those assumptions, not a real marketplace (see
> [ARCHITECTURE §6.3](ARCHITECTURE.md#63-synthetic-data-limitations)).

This document covers the data side of MGIP end to end: generating the synthetic dataset,
validating and loading it, the `core` and `mart` schemas, the 17 governed KPIs, the return and
cancellation lifecycle, schema migrations and the quality checks. Customer analytics and the
seller-risk model are documented in [CUSTOMER_ANALYTICS.md](CUSTOMER_ANALYTICS.md) and
[SELLER_RISK_ML.md](SELLER_RISK_ML.md).

```
mgip generate ─► data/raw/<run_id>/ (Parquet + manifest) ─► mgip validate ─► mgip load (core, one transaction)
             ─► mgip transform (mart, KPI views, BI and agent views, assertions, agent grants; one transaction)
             ─► mgip quality (9 core + 27 mart assertions)
```

| Command | Purpose |
|---|---|
| `mgip generate --profile full --seed 42 --run-id <id>` | Generate a reproducible dataset (`--profile dev` is about 10x smaller) |
| `mgip validate --run-id <id>` | Validate a run; writes the report the loader requires |
| `mgip init-db` | Apply the idempotent `core` + `ops` DDL and migrations |
| `mgip load --run-id <id>` | Replace `core` with the validated run (one transaction) |
| `mgip transform` | Rebuild the mart in one transaction |
| `mgip quality` | Run every core and mart assertion (exit 1 on any failure) |
| `pytest -m integration` / `pytest -m dataset` | Test-database checks / parity of the loaded FULL mart with the Python reference |

## Contents

1. [Synthetic data generation](#synthetic-data-generation)
2. [Validation and loading](#validation-and-loading)
3. [Schemas and the core data model](#schemas-and-the-core-data-model)
4. [Mart: star schema and KPIs](#mart-star-schema-and-kpis)
5. [The 17 governed KPIs](#the-17-governed-kpis)
6. [Conversion attribution](#conversion-attribution)
7. [Return and cancellation lifecycle](#return-and-cancellation-lifecycle)
8. [Database migrations](#database-migrations)
9. [Quality checks](#quality-checks)
10. [Known limitations](#known-limitations)

## Synthetic data generation

### Running

```powershell
mgip generate --profile dev  --seed 42                    # ~10k orders, about 1 s plus checks
mgip generate --profile full --seed 42 --run-id my_run    # ~100k orders, about 19 s end to end
mgip generate --help
```

Output goes to `data/raw/<run_id>/` (git-ignored):

| File | Content |
|---|---|
| `<table>.parquet` × 11 | categories, customers, sellers, products, sessions, orders, order_items, payments, shipments, returns, reviews |
| `manifest.json` | run_id, schema_version, generator_version, profile and volumes, seed, config_hash, generated_at, time window and snapshot, row counts, per-file SHA-256, dataset_fingerprint, library versions, timings, peak memory, quality summary |
| `config_snapshot.json` | validated generator config, KPI shared definitions and attribution rules used |
| `generation_report.json` | every data quality check (191) and a descriptive profile of the data |
| `_truth/*.parquet` | latent generator variables (seller quality, customer purchase rate, intended attribution scenario). **For evaluation only. Never load into `core` and never use as model features.** |

The CLI exits with a non-zero code if any quality check fails. The run directory is written
atomically (a temp dir is renamed on success) and is never overwritten without `--overwrite`.

### Reproducibility

- Each entity draws from its own child stream of `numpy.random.SeedSequence(seed)`. The stream list is append-only, so changing one entity never shifts another's random numbers.
- Parquet files are written from explicit Arrow schemas, with no pandas metadata, fixed row groups and zstd compression. Identical data therefore gives byte-identical files.
- `dataset_fingerprint` is the SHA-256 over the 11 table hashes. Same seed + profile + config hash + library versions ⇒ same fingerprint.
- Faker only builds small seeded name pools, and its output can change between Faker versions. The manifest records all library versions.

### Snapshot semantics

The data is a snapshot taken at `end_date + 1 day` (2026-01-01 00:00 UTC). Events that would happen
later are not observed yet. That produces realistic in-flight states (`in_transit`, `label_created`,
`processing`, `pending` payments, returns still in `requested`/`approved`) and exercises the KPI
maturity rules. `promised_delivery_date` may fall after the snapshot (it is a promise, not an event).

### Model per entity

| Entity | Mechanism (all parameters in config unless listed below) |
|---|---|
| Categories | 8 top-level categories, 35 leaf subcategories. Products sit on leaves and commission is inherited from the parent |
| Sellers | Latent quality `q ~ Beta(8, 2)`. Tiers follow quality with noise (gold best). Lognormal size sets demand share. 45% onboard before the window |
| Products | Every seller has ≥ 1 product. Count per seller ∝ size. Lognormal price inside the category range, 60% charm pricing (.99), cost ratio U(0.45, 0.80). Listed after the seller onboards |
| Customers | Signups follow growth × seasonality. 15% never buy. First order = signup + 1 h + Exp(14 d). Active lifetime Exp(540 d), then churn. Purchase rate ~ Gamma(0.8), so counts are negative-binomial. The rate scale is solved to hit `target_orders` |
| Orders | Timestamps follow weekly, monthly and hour-of-day intensity inside each customer's active window. Items = 1 + Poisson(1.4). Extra items come from the first item's seller with p = 0.6, else from the catalog. A product is only ordered after it is listed |
| Pricing | Integer cents throughout. Historical unit price = list price deflated by 3%/yr. Seller markdowns on 15% of lines. Order promos (22% overall, ×1.5 in Nov–Dec, ×1.3 on first orders) are allocated to lines, with the remainder on the largest line. Free shipping above thresholds. 7% tax, rounded half up |
| Sessions | Built from `kpi_definitions.yaml#conversion_attribution`: checkout sessions (converted, 15% anonymous at start, 12% timed out ≤ 20 min before the order), outside-window and customer-mismatch sessions for the 3% unattributed orders, browse and bot traffic. Volumes are derived so conversion = 4%, bots = 3%, anonymous ≈ 35%, bounce ≈ 40% and cart abandonment ≈ 70% |
| Payments | 2% of non-COD first attempts fail. Half retry successfully (a second payment row) and the rest cancel the order (`payment_failed`). Bank transfers settle after a lognormal delay (median 4 h). COD is paid on delivery |
| Shipments | One per (order, seller). Handling time is lognormal with median `16 + 50·(1 − q)²` hours. Transit is gamma plus a carrier-specific exponential delay. 0.3% are lost (declared after 14 days). Promised date = order date + method days |
| Cancellations | Whole-order and always before anything ships. Reason rates match config: `out_of_stock` hazard ∝ (1 − q)², `delivery_too_slow` when nothing has shipped after 1.5 days, plus customer-initiated and payment-failure cancellations |
| Returns | p = 8% × category multiplier × seller factor. Low-quality sellers shift reasons toward seller-fault reasons. Requested within the 30-day return window. Terminal status drawn from config, shown at the stage reached by the snapshot. 10% partial refunds. **Lifecycle (generator 0.2.0, schema 2.1.0)**: authorization-first, with decision (approve/reject) + U(0.5, 3) d, receipt + U(2, 10) d, refund + U(0.5, 3) d (`assumptions.returns.lifecycle`). Only the stages reached by the snapshot get a timestamp. See [Return and cancellation lifecycle](#return-and-cancellation-lifecycle) |
| Reviews | Verified: 22% of delivered lines (more likely after a late delivery or return), up to 60 days after delivery. Ratings come from an ordinal model: latent N(shift, 1) cut at the baseline distribution's quantiles. The shift is lowered by late delivery, returns and low seller quality, then centered so the overall mix follows the baseline. Unverified: 5 per 1,000 lines, `order_item_id` NULL. 60% have text |

#### Minor assumptions kept in code (named constants)

| Constant | Value | Module |
|---|---|---|
| `RETRY_SAME_METHOD_SHARE` | 0.6 | fulfillment |
| `HOLIDAY_CODE_SHARE`, `SAVE10_SHARE` | 0.6, 0.5 | orders |
| `SAME_SELLER_GIVE_UP_ATTEMPT` | 25 redraw rounds | orders |
| `OWN_CHANNEL_SHARE` | 0.5 | sessions |
| `BOT_BOUNCE_SHARE`, `BOT_DESKTOP_SHARE`, `BOT_DIRECT_SHARE` | 0.5, 0.8, 0.6 | sessions |
| `FILLER_SENTENCE_SHARE` | 0.3 | aftersales |
| Stage durations (approve, receive, refund) | U(0.5,3), U(2,10), U(0.5,3) days | aftersales |

### Schema additions vs. the original table list

- `payments.attempted_ts` (NOT NULL): failed attempts have no `paid_ts`, so the attempt time is needed.
- `sellers.seller_name`: display name.
- `returns.approved_ts`, `rejected_ts`, `refunded_ts`, `lifecycle_version` (schema 2.1.0, Phase 5B). The
  lifecycle delays equal the constants used before 0.2.0 and are drawn in the same order, so for a given
  seed every other column of every table is identical to a 0.1.0 run (verified for `dev_s42` and `full_s42`).
- Status vocabularies produced: payments `succeeded | failed | refunded | pending | cancelled`;
  shipments `label_created | in_transit | delivered | lost`. Order and return statuses come from the KPI catalog.

### Data quality checks (203)

Run automatically by the CLI. `mgip.generation.quality` contains them, and the unit tests corrupt data to prove the checks catch it.

| Family | Count | Examples |
|---|---|---|
| primary_key | 11 | unique, non-null, dense ids |
| nullability | 81 | every NOT NULL column in the schema contract |
| foreign_key | 23 | all FKs, composite (product, seller) and (order_item, product, seller), one shipment per (order, seller) |
| timestamp | 30 | nothing after the snapshot, signup ≤ order, listed ≤ ordered, shipped ≤ delivered, returns within window, reviews after delivery |
| business | 29 | cent-exact line and order totals, discount allocation, status vocabularies, cancelled ⇒ no shipments, one non-failed payment per order, refund ≤ line total |
| attribution | 8 | bots never convert, the reference attribution **exactly matches the generator's intended scenario for every order**, ~3% unattributed, anonymous and multi-order conversions exist, conversion within 5% of target |
| reviews | 6 | rating 1–5, verified ⇔ order_item, one per line, reviewer = order customer |
| seller_quality | 3 | defect rate vs latent quality (Spearman < −0.3), tier ordering, p90 ≥ 2× p10 |

## Validation and loading

```powershell
docker compose up -d --wait              # PostgreSQL 16 on POSTGRES_PORT (5433 here; 5432 was taken)
mgip healthcheck                         # roles, schemas, read-only enforcement
mgip init-db                             # idempotent core + ops DDL (load also applies it)
mgip validate --run-id full_s42_a        # -> data/processed/<run_id>/validation_report.json + ops rows
mgip load     --run-id full_s42_a        # refuses to run without a passing report for the same fingerprint
pytest -m integration                    # integration tests (separate database: POSTGRES_TEST_DB)
```

### Flow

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

### Validation (`mgip.validation`)

| Family | What | Severity |
|---|---|---|
| integrity | manifest keys, supported schema version (2.1.0 current, 2.0.0 legacy; a run is checked against its own contract, then upgraded, see [Database migrations](#database-migrations)), SHA-256 of 11 tables + 3 truth files, fingerprint, row counts, exact Parquet schema (names, order, Arrow types, nullability) | error. Nothing is parsed if this fails |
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

### Loading (`mgip.db`, `mgip.pipeline`)

- **Type mapping** (`mgip.db.copy.compatible_pg_types`): int16→smallint+, int32→integer/bigint, int64→bigint,
  decimal(p,s)→numeric(p,s) exactly, string→text, bool→boolean, timestamp[us,UTC]→timestamptz, date32→date.
  Nullability must match the DDL. The live columns are checked before every load.
- **COPY**: per record batch (200k rows), PyArrow C++ CSV writer, `FORMAT csv`. All non-NULL values are
  quoted and NULL is the unquoted empty field. UTC timestamps are written as naive UTC wall time under
  `SET LOCAL TimeZone='UTC'` (20× faster than PyArrow's tz formatting; non-UTC zones are rejected).
- **Idempotency**: every load replaces `core` (TRUNCATE + COPY in the same transaction). Reloading a run
  yields byte-identical table content, and the replaced run is recorded in `ops.pipeline_runs.details`.

## Schemas and the core data model

| Schema | Purpose | Owner | Readers |
|---|---|---|---|
| `core` | Cleaned, normalized source-of-truth tables with full constraints | `mgip_app` | `mgip_app` |
| `mart` | Star schema, aggregates, KPI views, customer and seller-risk objects, ML registry, `bi_*` and agent views | `mgip_app` | `mgip_bi` (all), `mgip_agent` (allowlisted objects and columns only) |
| `ops` | `pipeline_runs`, `data_loads`, `data_quality_results`, `schema_migrations`; `agent_grants` | `mgip_app` | `mgip_app` |

I dropped a separate `raw`/`staging` schema on purpose. The Parquet files under `data/raw/<run_id>/`
already are the immutable raw layer, and validation runs before load. Adding another schema would only
duplicate data.

### Core tables (`core`)

```
categories ─┐
            ├──< products >──── sellers
            │        │             │
customers ──┼──< orders ──< order_items >─┘
    │       │      │  │          │  │
    │       │      │  │          │  └──< returns
    │       │      │  │          └──o< reviews >── customers, products, sellers
    └──< sessions ─┘  ├──< payments
                      └──< shipments >── sellers

  ──<  one-to-many        ──o<  optional (nullable FK)
```

| Table | Grain / PK | Key columns | Foreign keys |
|---|---|---|---|
| `categories` | `category_id` | `category_name`, `parent_category_id`, `commission_rate` | `parent_category_id → categories` (nullable) |
| `customers` | `customer_id` | `signup_ts`, `country`, `region`, `city`, `acquisition_channel`, `marketing_opt_in` | — |
| `sellers` | `seller_id` | `seller_name`, `onboarded_ts`, `country`, `region`, `seller_tier`, `primary_category_id` | `primary_category_id → categories` |
| `products` | `product_id` | `product_name`, `brand`, `list_price`, `unit_cost`, `weight_g`, `created_ts`, `is_active` | `seller_id → sellers`, `category_id → categories` |
| `sessions` | `session_id` | `session_start_ts`, `session_end_ts`, `channel`, `device_type`, `landing_page_type`, `pages_viewed`, `added_to_cart`, `is_bounce`, `is_bot_traffic` | `customer_id → customers` (nullable: anonymous) |
| `orders` | `order_id` | `order_ts`, `order_status`, `currency`, `items_subtotal`, `discount_amount`, `shipping_fee`, `tax_amount`, `total_amount`, `promo_code`, `cancelled_ts`, `cancellation_reason` | `customer_id → customers`, `session_id → sessions` (nullable) |
| `order_items` | `order_item_id` | `quantity`, `unit_price`, `unit_cost_snapshot`, `discount_amount`, `line_total` | `order_id → orders`, `product_id → products`, `seller_id → sellers` |
| `payments` | `payment_id` | `payment_method`, `payment_status`, `amount`, `installments`, `attempted_ts`, `paid_ts` | `order_id → orders` |
| `shipments` | `shipment_id` (one per seller per order) | `carrier`, `shipping_method`, `shipped_ts`, `promised_delivery_date`, `delivered_ts`, `shipment_status` | `order_id → orders`, `seller_id → sellers` |
| `returns` | `return_id` | `requested_ts`, `return_reason`, `return_status`, `refund_amount`, `received_ts`, `approved_ts`, `rejected_ts`, `refunded_ts`, `lifecycle_version` (core-2.1.0) | `order_item_id → order_items` |
| `reviews` | `review_id` | `rating`, `review_text`, `review_ts`, `verified_purchase` | `order_item_id → order_items` (nullable), `customer_id → customers`, `product_id → products`, `seller_id → sellers` |

#### `core.reviews` constraints

| Column | Type | Constraint |
|---|---|---|
| `review_id` | `BIGINT` | `PRIMARY KEY` |
| `order_item_id` | `BIGINT NULL` | FK → `order_items`. Partial `UNIQUE` index `WHERE order_item_id IS NOT NULL` (at most one review per purchased line) |
| `customer_id` | `BIGINT NOT NULL` | FK → `customers` |
| `seller_id` | `BIGINT NOT NULL` | Composite FK `(product_id, seller_id) → products(product_id, seller_id)`, so the product really belongs to that seller |
| `product_id` | `BIGINT NOT NULL` | Composite FK `(order_item_id, product_id, seller_id) → order_items(order_item_id, product_id, seller_id)`, so a verified review matches its line (MATCH SIMPLE skips it when `order_item_id` is NULL) |
| `rating` | `SMALLINT NOT NULL` | `CHECK (rating BETWEEN 1 AND 5)` |
| `review_text` | `TEXT NULL` | `CHECK (review_text IS NULL OR length(review_text) BETWEEN 1 AND 5000)`, so empty strings become NULL during validation |
| `review_ts` | `TIMESTAMPTZ NOT NULL` | — |
| `verified_purchase` | `BOOLEAN NOT NULL` | `CHECK (verified_purchase = (order_item_id IS NOT NULL))` |

The composite FKs need supporting unique keys: `UNIQUE (product_id, seller_id)` on `products` and
`UNIQUE (order_item_id, product_id, seller_id)` on `order_items`. Two rules span tables and can't be
CHECK constraints. They are enforced in `mgip.validation` and asserted in `sql/quality`:

- `reviews.customer_id` equals the customer of the order that contains `order_item_id`, for verified reviews;
- `review_ts` falls on or after the line's shipment `delivered_ts`, for verified reviews.

Only **verified** reviews feed seller metrics (defect rate, risk). Unverified reviews can't be tied to
a fulfilled order, so they appear only in product rating views, clearly labeled.

Design notes:

- **Marketplace modeling.** One order can contain items from several sellers. `seller_id` sits on
  `order_items` and `shipments`, not on `orders`, so seller metrics and SLA are attributed correctly.
- **Price snapshots.** `order_items.unit_price` and `unit_cost_snapshot` capture values at purchase
  time, so later price changes don't rewrite history.
- **Money** is `NUMERIC(12,2)` (never float), and timestamps are `TIMESTAMPTZ` in UTC.
- **Enumerations** (`order_status`, `payment_method`, …) are `TEXT` with `CHECK` constraints rather
  than PostgreSQL `ENUM` types, which makes them easier to evolve and easier for Power BI and the LLM
  to read.
- **Temporal integrity** is enforced with `CHECK` constraints where it involves a single row (e.g.
  `delivered_ts >= shipped_ts`). Cross-table rules (shipment after order) are checked in `validation`
  and `sql/quality`.
- **Indexes** go on every FK and on the main time columns (`orders.order_ts`, `sessions.session_start_ts`).

### DDL highlights (`sql/ddl/001_core.sql`)

11 PKs, 18 FKs (3 composite), 5 UNIQUE, 55 CHECK, 36 indexes. Composite FKs:
`order_items(product_id, seller_id) → products`, `reviews(product_id, seller_id) → products`,
`reviews(order_item_id, product_id, seller_id) → order_items` (MATCH SIMPLE, so unverified reviews skip it).
Partial unique indexes enforce one final (non-failed) payment per order and one review per purchased line.
`UNIQUE (order_id, seller_id)` on shipments. Deletion: CASCADE only for owned parts of an order,
SET NULL for `sessions.customer_id` (anonymization), RESTRICT elsewhere.

Cross-table rules are asserted by `sql/quality/core/*.sql` inside the load transaction: order totals vs
lines, shipments ↔ (order, seller) pairs, verified reviewer = buyer and review after delivery, returns after
delivery, final payment = total, no bot-session orders, product listed before ordered, order after signup.

### Security

Roles are unchanged. `core` and `ops` are owned by `mgip_app` with no grants to consumers. `mgip_bi` and
`mgip_agent` have USAGE on `mart` only, default read-only transactions, and (agent) a statement timeout.
Integration tests verify the denials. Errors are sanitized before they are persisted or logged.

## Mart: star schema and KPIs

```powershell
mgip load --run-id full_s42_a      # core (needs a passing `mgip validate`)
mgip transform                     # rebuild mart in ONE transaction, all mart assertions before COMMIT
mgip quality                       # 9 core + 27 mart assertions (current), read-only, exit 1 on any failure
pytest -m integration              # mart tests on POSTGRES_TEST_DB (micro fixture + small run)
pytest -m dataset                  # parity of the main DB's mart with the Python reference
```

### Build

`mgip transform` (src/mgip/pipeline/transform.py) runs in a single transaction with `TimeZone = UTC`:

1. `sql/marts/00_kpi_params.sql` creates `mart.kpi_params` and `mart.seller_risk_thresholds`. Python fills
   them from `config/kpi_definitions.yaml` (shared definitions, attribution), `config/seller_risk_rules.yaml`
   and the loaded run's manifest (`snapshot_ts` = the KPI "data end"). **No rule, window or threshold is
   hardcoded in SQL.**
2. `sql/marts/NN_*.sql` (dims → facts → aggregates), then `sql/kpis/NN_*.sql` (views), in name order.
   Every table has an explicit DDL and column list. Foreign keys are added after each bulk insert, so
   they're validated in one set-based pass (6× faster than per-row triggers; integrity is unchanged).
3. `ANALYZE`, then every `sql/quality/mart` assertion (27). Any failure rolls back the whole rebuild and the
   previous mart stays live (PostgreSQL DDL is transactional). `ops.pipeline_runs` records `failed`.

### Power BI presentation views (`sql/bi/`)

`bi_sessions_daily` (sessions by date x channel x device x landing page x visitor/bot type, approved funnel
counts), `bi_seller_risk_latest` (one row per seller at the data end: rule tier, pooled-rate components, ML
status/probability of the current model, model inputs), `bi_ml_predictions`, `bi_ml_model_current`, and `bi_customer_profile` (agg_customer_profile + UTC purchase dates computed in SQL, because the Power BI PostgreSQL connector exposes TIMESTAMPTZ as a zone-less, possibly local-time, datetime).
Aggregations and joins only (no new definitions); mart assertion 25 reconciles them on every transform. A probability is shown only from a model trained on the loaded dataset run, and only for sellers still low/medium at the snapshot (stale predictions are withdrawn, never shown as current).

### Seller-risk ML tables

`44_ml_params`, `45_ml_seller_features` and `46_ml_seller_labels` build point-in-time model features
and forward outcome labels for every `seller_risk_rule_tiers` row. The registry tables
(`ml_feature_sets`, `ml_training_runs`, `ml_model_versions`, `ml_evaluation_metrics`, `ml_predictions`)
are created by `sql/ddl/005_ml_registry.sql`, written only by `mgip ml`, and never dropped by the
transform. See [SELLER_RISK_ML.md](SELLER_RISK_ML.md). Approved KPI objects are unchanged.

### Star schema and grains

| Object | Grain (PK) | Notes |
|---|---|---|
| `dim_date` | day (`date_key`) | gap-free from the earliest seller onboarding to max(promise date, snapshot). Weekday, ISO week, month, US retail holidays, `is_in_observation_window` |
| `dim_customer` | customer | cohort = month of first **non-cancelled** order, first-order attributes, 90-day / 12-month eligibility flags (`has_repeat_within_90d` NULL when censored) |
| `dim_seller` | seller | tier, primary category, product counts |
| `dim_product` | product | category hierarchy flattened (leaf + top), current commission rate |
| `fct_order_items` | order line | **atomic money fact**: gross, line total, COGS, commission snapshot, refunds, NMV, net revenue, maturity flags, the 4 seller-defect components with point-in-time timestamps |
| `fct_orders` | order | money **rolled up from lines** (never re-joined), attribution reason + attributed session |
| `fct_sessions` | session | eligibility, attributed order count, converted (once), resolved customer |
| `fct_shipments` | shipment (= order × seller, UNIQUE) | due / on-time / late, handling hours, delivery days (exact NUMERIC) |
| `fct_returns` | return | completed / rejected / seller-fault flags, days to return |
| `fct_reviews` | review | verified flag, negative flag (verified only), days after delivery |
| `agg_customer_cohorts` | cohort_month × months_since_first_order | full triangle. Cells not fully observed have NULL measures |
| `agg_seller_monthly` | seller × month | numerators + denominators for every rate. Defect rate NULL below min volume or inside the return window |
| `seller_risk_rule_tiers` | seller × monthly snapshot | **rule-based** tier (not ML), point-in-time trailing window, `insufficient_data` per policy |
| `agg_daily_kpis` | day | additive components, each on its KPI's period date. Daily ratios are for convenience only |

**Fanout control.** Returns and reviews are pre-aggregated to one row per line before joining. The
shipment join is 1:1 by the core UNIQUE (order, seller). Order money is a roll-up of its lines.
Assertions 01, 04, 05, 09 and 15 prove row parity with core and money reconciliation. The tests show that
a naive `orders × lines × shipments` join inflates money while the mart doesn't.

**Exactness.** Money is NUMERIC(…,2). Net revenue is NUMERIC(20,6) unrounded (NMV × rate). Derived
rates and durations are unconstrained NUMERIC, so stored values compare exactly against thresholds.

### KPI implementation (all 17, `config/kpi_definitions.yaml`)

| Area | KPI | View (period) |
|---|---|---|
| Value | gmv, nmv, net_revenue, take_rate, order_count, aov | `v_kpi_value_monthly` (order month) |
| Funnel | session_conversion_rate, cart_abandonment_rate | `v_kpi_funnel_monthly` (session-start month), `v_attribution_coverage_monthly` |
| Customers | repeat_purchase_rate_90d | `v_kpi_repeat_purchase_90d` (cohort) |
| | cohort_retention_rate | `v_kpi_cohort_retention` |
| | customer_nmv_12m | `v_kpi_customer_nmv_12m` (cohort) |
| Profitability | gross_margin_rate | `v_kpi_gross_margin_monthly` (order month) |
| Operations | cancellation_rate, return_rate | `v_kpi_cancellation_monthly`, `v_kpi_return_rate_monthly` (order month) |
| | on_time_delivery_rate | `v_kpi_on_time_delivery_monthly` (promised month) |
| | avg_delivery_days (+ median, p90) | `v_kpi_delivery_days_monthly` (delivered month) |
| | seller_defect_rate | `v_kpi_seller_defect_rate` (seller × trailing window) |
| all | one row per KPI, whole dataset | `v_kpi_summary` |

#### Business definitions (audited; the seller_defect_rate edge cases are recorded in the KPI catalog)

- **Data end** = the run's `snapshot_ts`. "At least 90 days / 12 months before the data end" means the
  first order is ≤ snapshot − 90 days / − 12 months.
- **(a) Out-of-stock cancellation**: the reason is recorded per order. It's charged to a seller **only when
  evidence identifies the seller**, which means a single-seller order. On multi-seller orders it's kept as
  an unattributed seller-fault cancellation: it counts in the platform cancellation rate,
  `fct_orders.fault_cancellation_attribution = 'unattributed_multi_seller'`, and
  `agg_seller_monthly.unattributed_fault_cancel_lines`. It is never charged to any seller. No
  allocation is invented.
- **(b) Late handling**: the 2-day clock starts when the order becomes shippable: `order_ts` for
  cash on delivery, payment capture for prepaid methods. An order never paid (payment failed, or
  pending bank transfer) carries no handling obligation. A line is late if it shipped after the
  deadline, or hadn't shipped by the deadline while the order was still open. Orders cancelled before
  the deadline are never late. Each seller in a multi-seller order is judged on its own shipment.
- **(c) Seller-fault returns, point-in-time** (revised in Phase 5B, see
  [Return and cancellation lifecycle](#return-and-cancellation-lifecycle)): a seller-fault request counts at snapshot S if it was
  requested before S and **not rejected before S**. Since core-2.1.0 a rejection is dated
  (`rejected_ts`, `lifecycle_version = 2`), so a request rejected after S still counts at S and drops
  out from the first snapshot after its rejection. Receipt, approval and refund times don't affect (c).
  Legacy rows (`lifecycle_version = 1`, rejection undated) keep the Phase 4 rule: a request counts
  whatever its final status at historical snapshots, and the final status is used only at the data-end
  snapshot, where it is observed.
- **(d) Negative verified review**: counts at S when review_ts < S.
- **Commission**: one static rate per category for the whole dataset (config and core have no rate history),
  so the line snapshot equals the category rate. A slowly changing dimension isn't needed.
- **Summary scope**: `cohort_retention_rate` = month 1, pooled over fully observed cohorts.
  `seller_defect_rate` = pooled (Σ defects / Σ lines) over sellers whose KPI is defined (≥ min lines) in the
  trailing window at the data-end snapshot. Every ratio in `v_kpi_summary` is a pooled numerator/denominator,
  never an average of rates.
- `agg_seller_monthly` is an as-of-data-end scorecard. Only `seller_risk_rule_tiers` is point-in-time.

#### Impact of the definitions audit (FULL)

| Metric | Before audit | After |
|---|---|---|
| Lines charged an out-of-stock defect | 2,367 (incl. 1,489 on multi-seller orders) | 878 (single-seller only); 1,489 unattributed |
| Late-handling lines | 5,851 | 5,433 (bank-transfer lines late only because of the customer's payment delay removed) |
| Pooled seller defect rate at data end | 0.0905 (3,064 / 33,875, all sellers) | 0.0825 (2,388 / 28,940, sellers with ≥ 20 lines) |
| Tiers at data end (high / medium / low / insufficient) | 158 / 154 / 171 / 717 | 144 / 142 / 197 / 717 |
| Historical risk rows hiding an undated rejection | 1,356 of 27,595 (look-ahead) | 0. These rows now count 1,703 more requests |
| All other KPIs | – | unchanged (GMV, NMV, take rate, conversion, retention, return, on-time…) |

`tests/integration/test_mart_point_in_time.py` mutates only future information (flips every return to
rejected, deletes later reviews and returns, delays later shipments). Historical rows stay identical
while the data-end row changes. With the old rule the same test fails (defect_lines differ in 16.6% of
historical rows).

### Reconciliation evidence

- `mgip.analytics.kpi_reference`: an independent pandas implementation on `core` (integer cents,
  exact fractions). **All 17 KPIs match** on the micro fixture, the generated small run, DEV and FULL. Money
  diff = 0.00, ratios ≤ 1e-20, avg delivery days ≤ 1e-8.
- **Attribution**: every order's reason and every session's eligibility, conversion, order count and
  resolved customer are identical to `mgip.analytics.attribution` (2,441,031 sessions on FULL).
- **Micro fixture** (`tests/integration/test_mart_micro.py`): 17 KPI values computed by hand, plus line
  flags, attribution rows, the cohort triangle, seller month and risk tier, and fanout.

### Measured performance (initial mart build; FULL, Windows + Docker Desktop, PostgreSQL 16)

Later phases added objects and assertions; current timings are in [OPERATIONS.md](OPERATIONS.md) §4a.

| Step | Time |
|---|---|
| `mgip transform` (whole transaction) | 33.9 s (35.5 s wall); `31_fct_orders_sessions` ≈ 15 s (2.44M sessions, one scan) |
| mart assertions inside transform | 5.3 s |
| `mgip quality` (25 assertions) | 4.5–6.0 s (8.4 s wall) |
| `pytest -m dataset` (reference parity on FULL) | 62 s |
| DEV transform / quality | 9.9 s / 0.7 s |

Before the FK change, the FULL transform took 198 s.

### Mart objects by area

| Object | Type | Grain |
|---|---|---|
| `dim_date` | dimension | calendar day (with week, month, quarter, holiday flags) |
| `dim_customer` | dimension | customer (+ `cohort_month`, first-order attributes) |
| `dim_seller` | dimension | seller |
| `dim_product` | dimension | product (category hierarchy flattened) |
| `fct_orders` | fact | order (GMV, net revenue, discount, status flags, first-order flag) |
| `fct_order_items` | fact | order line (revenue, cost, margin, commission, return flag) |
| `fct_sessions` | fact | session (funnel flags: cart, converted) |
| `fct_shipments` | fact | shipment (lead time, delivery days, on-time flag, late days) |
| `fct_returns` | fact | return (refund, reason, days to return) |
| `fct_reviews` | fact | review (rating, verified flag, days after delivery, negative flag) |
| `agg_customer_cohorts` | aggregate | cohort_month × months_since_first_order |
| `agg_seller_monthly` | aggregate | seller × month scorecard |
| `agg_daily_kpis` | aggregate | day (additive components per KPI period date) |
| `seller_risk_rule_tiers` | rule-based policy | seller × monthly snapshot (point-in-time trailing window) |
| `kpi_params`, `seller_risk_thresholds` | build parameters | filled from config at transform time |
| `v_kpi_*`, `v_kpi_summary` | views | KPI families + one row per KPI (see the mart section below) |
| `ml_seller_features`, `ml_seller_risk_labels`, `ml_*` registry | ML | seller × snapshot features and labels; feature sets, runs, model versions, metrics, predictions ([SELLER_RISK_ML.md](SELLER_RISK_ML.md)) |
| customer objects | customer analytics | occasions, intervals, as-of RFM, churn labels, profile ([CUSTOMER_ANALYTICS.md](CUSTOMER_ANALYTICS.md)) |
| `bi_*` views, `agent_dataset_info`, `agent_sessions_monthly` | presentation | Power BI views; AI-analyst context and small-cell-protected sessions |

Power BI relates every fact to the dimensions through single-direction, many-to-one relationships on
surrogate-free natural keys. The IDs are already clean integers, so surrogate keys would add complexity
without any benefit.

## The 17 governed KPIs

[config/kpi_definitions.yaml](../config/kpi_definitions.yaml) defines 17 KPIs. Each one records its
business meaning, formula, aggregation type, numerator, denominator, unit, direction, grain, period
date, sources, NULL handling and edge cases. Shared vocabulary lives in `shared_definitions`: order
statuses, seller-fault reasons, the handling SLA, the return window and minimum volumes. A KPI
therefore never redefines "cancelled" or "seller fault" in its own way.

Value KPIs are separated on purpose:

| KPI | What it answers | Includes cancellations? | Discounts | Refunds |
|---|---|---|---|---|
| `gmv` | How much did customers try to buy? | yes | before | not deducted |
| `nmv` | How much merchandise was kept and paid for? | no | after | deducted |
| `net_revenue` | What did the **platform** earn? (commission on NMV) | no | after | deducted (commission reversed) |
| `take_rate` | What share of NMV does the platform keep? | — | — | — |
| `aov` | How big is a typical successful basket? | no (denominator also non-cancelled) | after | **not** deducted (pair with `return_rate`) |

Changes from the first draft of the catalog:

- `nmv` added.
- `net_revenue` redefined as platform commission revenue, because it previously overlapped with NMV.
- `marketplace_commission_revenue` replaced by `take_rate`.
- `repeat_purchase_rate` became `repeat_purchase_rate_90d`, which controls for right-censoring.
- `customer_lifetime_value_12m` renamed `customer_nmv_12m`, so the name says what is actually measured.
- `seller_defect_rate` now includes negative verified reviews.

**Maturity rules.** Metrics that depend on events after the order (returns, refunds, repeat
purchases, retention, 12-month value) either restrict their denominator to fully observed units or
return NULL for immature cells. This keeps recent periods from looking artificially good.

The implementation of each KPI (view and period basis) is listed in the mart section above. The AI analyst's aliases, formats, caveats and approved query templates for each KPI are in [AGENT_SEMANTIC_LAYER.md](AGENT_SEMANTIC_LAYER.md) (generated).

## Conversion attribution

The rules are defined once, in `config/kpi_definitions.yaml#conversion_attribution`. They are
implemented as an executable spec in
[src/mgip/analytics/attribution.py](../src/mgip/analytics/attribution.py) and pinned by
`tests/unit/test_attribution.py`. The Phase 2 generator and the Phase 4 `mart.fct_sessions` SQL must
follow the same rules, and Phase 4 reconciles the SQL output against the Python reference on
generated data.

**Model: checkout session.** Each order records the session in which checkout happened
(`orders.session_id`). No multi-touch or cross-session credit is given. This is the simplest model
that is unambiguous and auditable, and channel-level multi-touch attribution is out of scope.

| Concept | Rule |
|---|---|
| **Eligible session** | Valid start timestamp, `session_end_ts` NULL or ≥ start, and `is_bot_traffic = false`. Bounced sessions are eligible. |
| **Attribution window** | `session_start_ts ≤ order_ts ≤ COALESCE(session_end_ts, session_start_ts) + 30 min`, inclusive. This covers checkouts that finish after the session times out. |
| **Attributed order** | Has a `session_id` pointing to an eligible session, falls inside the window, and either the session is anonymous or `session.customer_id = order.customer_id`. Order status is ignored (measured at placement). |
| **Converted session** | An eligible session with ≥ 1 attributed order. |
| **Multiple orders per session** | The session counts **once** as converted. Its orders still count individually in order KPIs, and `orders_per_converted_session` is reported separately. |
| **Anonymous sessions** | `customer_id IS NULL`. Eligible, in the denominator, and able to convert (guest checkout or login at checkout). The customer-match rule is skipped, and `fct_sessions.resolved_customer_id` is taken from the first attributed order. |
| **Unattributed orders** | No `session_id`, unknown session, bot session, outside the window, or customer mismatch. They still count in every order KPI, are excluded from the conversion numerator, and the reason is recorded, which yields an **attribution coverage** metric. |
| **Period assignment** | By `session_start_ts` (UTC day). A session that starts at 23:55 and converts at 00:03 counts on the first day. |
| **Conversion rate denominator** | All eligible sessions that start in the period. |

The generator stays consistent through `data_generation.yaml#assumptions.attribution`:
`checkout_delay_minutes_max` must be ≤ the attribution window, bot sessions never convert, and about
3% of orders deliberately lack a valid session link so the coverage path gets exercised. A
cross-config unit test enforces the window constraint.

## Return and cancellation lifecycle

Cancellations are whole-order events and always happen before anything ships; their reasons, seller-fault attribution and the handling clock are defined in the mart business definitions above (items (a) and (b)). Returns follow a dated, authorization-first lifecycle:

### Process (authorization-first)

```
requested ──► approved ──► received ──► refunded
     │
     └──────► rejected            (decided without physical receipt)
```

The generator has always decided a return (approve or reject) **before** the item comes back,
and core has always forbidden `received_ts` on a rejected return. Phase 5B keeps that business
process. It records the decision and refund times that were previously computed and discarded.

### States and timestamps (`core.returns`, lifecycle_version = 2)

| `return_status` | meaning | requested_ts | approved_ts | rejected_ts | received_ts | refunded_ts | refund_amount |
|---|---|:-:|:-:|:-:|:-:|:-:|:-:|
| `requested` | awaiting decision (pending) | ✓ | – | – | – | – | – |
| `approved` | authorised, awaiting the item | ✓ | ✓ | – | – | – | – |
| `rejected` | terminal; no receipt, no refund | ✓ | – | ✓ | – | – | – |
| `received` | item back, refund pending | ✓ | ✓ | – | ✓ | – | – |
| `refunded` | terminal | ✓ | ✓ | – | ✓ | ✓ | ✓ |

**Chronology:**
- requested ≤ approved ≤ received ≤ refunded, and requested ≤ rejected.
- Approval and rejection are mutually exclusive.
- A refund requires approval and receipt.
- The database enforces all of this (`sql/ddl/004`): `ck_returns_lifecycle_state`,
  `ck_returns_lifecycle_chronology`, `ck_returns_decision_exclusive`, plus the 001 CHECKs.
- The generator and validator quality checks enforce the same rules.

**Transitions:**

| From | To | Event timestamp | Delay (config, days) |
|---|---|---|---|
| requested | approved | approved_ts | `request_to_decision` U(0.5, 3) |
| requested | rejected | rejected_ts | `request_to_decision` U(0.5, 3) |
| approved | received | received_ts | `approval_to_receipt` U(2, 10) |
| received | refunded | refunded_ts | `receipt_to_refund` U(0.5, 3) |

**Snapshot censoring:** each return gets a terminal outcome from `statuses`. The status shown is the
latest stage reached by the data-end snapshot, and only those stages' timestamps are written, so no
timestamp lies after the snapshot. Some states can be either final or still in flight at the
snapshot: `approved` (5% of returns never progress) and `received` (6%). The data, like a real
system, cannot tell those apart; both are simply pending at T.

### Pre-existing records (lifecycle_version = 1)

- Rows loaded before migration 004, and rows from schema-2.0.0 runs (`dev_s42_a`, `full_s42_a`), have
  **no recorded approval, rejection or refund time**.
- The migration marks them `lifecycle_version = 1` and leaves `approved_ts`, `rejected_ts` and
  `refunded_ts` **NULL**: unknown, never guessed.
- Nothing is inferred from `return_status`, `received_ts` or `refund_amount`.
- `ck_returns_legacy_undated` keeps it that way.
- The loader upgrades a 2.0.0 run in the same way: verified against its own contract, then given the
  four columns with NULL timestamps and version 1.

### Observability at a historical snapshot T

An event is observable at T only if its timestamp is **strictly before T**.

| Seller-risk component | Event used | Rule at T |
|---|---|---|
| (a) attributed out-of-stock cancellation | `cancelled_ts` | `< T` (unchanged) |
| (b) late handling | handling deadline / `shipped_ts` / `cancelled_ts` | unchanged (COD vs prepaid clock) |
| **(c) seller-fault return** | `requested_ts`, `rejected_ts` | requested `< T` **and not** rejected `< T` |
| (d) negative verified review | `review_ts` | `< T` (unchanged) |

For component (c):
- **Pending requests count.** A request that is pending, approved, received or refunded at T is a
  non-rejected request, which is the catalog definition of a seller-fault return.
- **Rejections count only from when they are dated.** A rejection decided at or after T is unknown
  at T, so the request still counts there. It drops out from the first snapshot after the rejection.
- **Receipt, approval and refund times never affect (c).** They are tested anyway.
- **Legacy rows** (rejection undated) keep the Phase 4 rule exactly. They count as not rejected at
  every historical snapshot, and their final status is used only at the data-end snapshot, where it
  is observed.
- **At the data-end snapshot both rules equal the final-status rule.** Every dated rejection is
  before the snapshot, so the `seller_defect_rate` KPI is unchanged on identical data.

**Not changed** (approved definitions):
- the 90-day window;
- the 20-line minimum;
- thresholds and tier precedence;
- the multi-seller out-of-stock attribution rule;
- the COD/prepaid handling clock;
- all KPI formulas;
- the data-end scorecard `agg_seller_monthly` (documented as not point-in-time).

### Verification

| What | Where |
|---|---|
| Generator: states, chronology, delays, censoring, determinism, legacy-config equivalence | `tests/unit/generation/test_return_lifecycle.py` |
| Quality checks detect lifecycle corruption | same file, `test_quality_detects_lifecycle_corruption` |
| Historical invariance (all future events changed), future rejection, future refund, future request, pending return | `tests/integration/test_mart_point_in_time.py` |
| Legacy rows: Phase 4 rule, invariance, parity | `tests/integration/test_return_lifecycle_db.py` |
| Migration: clean DB, down → up with row/key preservation, rollback refusal, DB rejects invalid rows | same file |
| Every `seller_risk_rule_tiers` column vs the Python reference | `tests/integration/risk_helpers.py` (small run, dataset) |
| Independent SQL recount of (c) | `sql/quality/mart/24_return_lifecycle_observability.sql` |

### Results (seed 42; SYNTHETIC)

| Run | Returns | requested / approved / rejected / received / refunded | Pre-existing columns vs 0.1.0 run |
|---|---:|---|---|
| `dev_s42_c` | 1,733 | 66 / 116 / 109 / 112 / 1,330 | identical (all 11 tables) |
| `full_s42_c` | 17,727 | 754 / 1,145 / 1,253 / 1,091 / 13,484 | identical (all 11 tables) |

Seller risk on FULL, before (Phase 5A, `full_s42_a`) vs after (`full_s42_c`):

| | Before | After |
|---|---:|---:|
| Seller-fault lines removed (rejected before the snapshot) | – | 1,701 on 1,354 historical rows |
| Rows with more defects | – | 0 |
| Data-end snapshot rows changed | – | 0 (KPI `seller_defect_rate` 0.082516 unchanged) |
| Historical tiers high / medium / low / insufficient | 2,742 / 2,470 / 3,367 / 20,216 | 2,646 / 2,484 / 3,449 / 20,216 |
| Tier changes | – | 176 (all one or two levels down; 111 sellers, 30 snapshots) |
| Pooled historical defect rate (classified rows) | 0.08854 | 0.08581 |

All 17 KPIs and every Phase 4 and 5A mart table are byte-identical between the two runs.

## Database migrations

### Framework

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
| `006_agent_allowlist.sql` | `agent-1-allowlist` | `mgip_agent` removed from mart default privileges and existing grants; `ops.agent_grants` (Phase 7B) |

### 006: agent allowlist

**Changes:**
- `ALTER DEFAULT PRIVILEGES FOR ROLE mgip_app IN SCHEMA mart REVOKE ALL ON TABLES / SEQUENCES FROM
  mgip_agent`. New mart objects are no longer readable by the agent. `mgip_bi` keeps its default
  SELECT, unchanged.
- `REVOKE ALL ON ALL TABLES / SEQUENCES IN SCHEMA mart FROM mgip_agent`.
- New table `ops.agent_grants`: the record of the grants written by the transform's grant step.
- The agent role name comes from the transaction setting `mgip.agent_role`, which `apply_ddl` sets
  from `MGIP_AGENT_USER`. The file fails closed when that role does not exist.
- The allowlisted grants themselves are not part of the migration. Every `mgip transform` applies
  them from `config/agent_allowlist.yaml`, in the transaction that rebuilds the mart
  (`src/mgip/agent/sql/grants.py`), and mart assertion `26_agent_privileges` checks them. See
  [AGENT_SQL_SECURITY.md](AGENT_SQL_SECURITY.md).

**Data:** none changed. All 17 KPIs, Phase 4/5A tables, risk tiers, ML tables and BI views are
hash-identical before and after on FULL.

**Recovery:** `sql/rollback/006_agent_allowlist_down.sql` (as `mgip_app`, in a transaction), together
with pre-Phase-7B code. It restores broad agent read access, so use it only to undo the phase.

### 004: return lifecycle

**Changes:**
- Adds `approved_ts`, `rejected_ts`, `refunded_ts` (NULL) and `lifecycle_version SMALLINT NOT NULL`
  to `core.returns`. The columns are appended, matching the Parquet contract order.
- Adds five CHECK constraints (see [Return and cancellation lifecycle](#return-and-cancellation-lifecycle)).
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

### Loader and contract versions

- `mgip.generation.schema.CONTRACTS` keeps every supported Parquet contract: `2.1.0` (current) and
  `2.0.0`.
- The reader verifies a run against **its own** manifest version, then upgrades it additively
  (`upgrade_table`).
- The loader's Arrow → PostgreSQL mapping check then compares the current contract with the
  migrated table.
- The config hash of 2.0.0 runs still verifies: unset blocks added later are left out of the
  fingerprint.

## Quality checks

Checks run at four points. Each SQL assertion must return zero rows.

| Where | What |
|---|---|
| Generation | 203 checks in `mgip.generation.quality` (see [generation](#synthetic-data-generation)) |
| Validation | pandera schemas, the generation checks re-run on typed files, DB-parity rules (see [validation](#validation-and-loading)) |
| Load | 9 core assertions (`sql/quality/core`) inside the load transaction |
| Transform / `mgip quality` | 27 mart assertions (`sql/quality/mart`) inside the transform transaction and on demand |

Core assertions: `01_order_totals_match_lines`, `02_orders_have_lines`, `03_shipments_match_order_sellers`, `04_verified_reviews_match_purchase`, `05_returns_after_delivery`, `06_final_payment_matches_total`, `07_orders_never_link_bot_sessions`, `08_products_listed_before_ordered`, `09_orders_after_customer_signup`.

Mart assertions: `01_fact_grain_matches_source`, `02_no_orphan_facts`, `03_dim_date_complete`, `04_order_money_matches_lines`, `05_gmv_nmv_reconcile_to_core`, `06_net_revenue_and_take_rate`, `07_attribution_consistency`, `08_cohort_bounds_and_censoring`, `09_seller_monthly_consistency`, `10_returns_refunds_consistency`, `11_delivery_sla_consistency`, `12_immature_states_preserved`, `13_daily_reconciles_to_summary`, `14_monthly_views_reconcile`, `15_no_fanout_in_joins`, `16_risk_tiers_follow_policy`, `17_defect_attribution_and_clock`, `18_customer_asof_complete`, `19_customer_scores_and_segments`, `20_purchase_occasions_reconcile`, `21_purchase_intervals_consistent`, `22_churn_labels_consistent`, `23_customer_activity_profile_reconcile`, `24_return_lifecycle_observability`, `25_bi_views_reconcile`, `26_agent_privileges`, `27_agent_sessions_monthly`.

## Known limitations



**Generation.**

- **Seller volume vs. the 90-day risk window.** About 238k lines over 1,200 sellers and 12 quarters averages roughly 16 lines per seller per quarter. In the latest 90-day window only ~40% of sellers reach `min_lines = 20` (180 d: ~57%, 365 d: ~67%). Under the approved rules most sellers are `insufficient_data` in any one window. The approved policy was kept; the seller-risk model treats insufficient data explicitly (never as a negative label; see [SELLER_RISK_ML.md](SELLER_RISK_ML.md)).
- **Typical seller is near the medium defect threshold.** With the approved base rates (8% returns, 52% of them seller-fault, 22% review rate), the median full-window seller defect rate is ~6.7% against the 6% medium threshold.
- **Realized order growth (+115% in 2024, +53% in 2025) exceeds `yearly_growth_rate` (25%).** Growth applies to acquisition and purchase intensity, and the customer base accumulates from a launch at `start_date`. This keeps cohorts clean (no left-censoring) but looks like a young marketplace.
- **Same-seller basket share is ~55% vs 60% configured,** because some sellers list only one product.
- **Reviews ≈ 49.5k vs the ~45k estimate in the architecture doc.** The configured 22% rate applies to ~224k delivered lines. The earlier estimate assumed fewer delivered lines.
- **Reading Parquet with plain `pandas.read_parquet`** shows nullable ids as float64 and money as `Decimal` objects. The loader reads with Arrow type mapping instead (see [validation and loading](#validation-and-loading)). The files themselves carry `int64` and `decimal(12,2)`.

**Loading.**

- COPY throughput through Docker Desktop's port forwarding on Windows is ~30k rows/s for `sessions`. The
  FULL load takes ~2 min, dominated by `sessions` (2.44M rows). Dropping and re-creating FKs/indexes inside the
  transaction, or binary COPY, are possible optimizations that haven't been done.
- DDL uses `CREATE ... IF NOT EXISTS`. Changing a table's definition requires a versioned migration
  (002–006 exist since; see [Database migrations](#database-migrations)).
- A load replaces the whole `core` dataset. Incremental loads are out of scope.
- Domain CHECK lists in the DDL mirror the current config. Adding a new channel or reason value needs a DDL change.

**Mart.**

- The full rebuild only works on a full reload. There are no incremental mart updates.
- 717 of 1,200 sellers are `insufficient_data` at the final snapshot (90-day window, ≥ 20 lines), as
  predicted by the generator analysis above. The approved policy was kept unchanged.
- Return lifecycle timestamps exist only for schema-2.1.0 data (Phase 5B). Legacy rows
  (`lifecycle_version = 1`) still count a later-rejected request at historical snapshots, because their
  rejection time was never recorded and is not guessed.
- Holiday flags use simple rules (no observed-day shifting). The time zone is UTC only.
- The transform drops and recreates only the objects its own files define. Renamed objects need a manual drop.

**Return lifecycle.**

- **Reviews and returns.** Review ratings and text are generated from the line's *final*
  non-rejected return. A review dated before the return request can therefore reflect that return.
  This is generator causality, not mart leakage: the review is observable at `review_ts`. Changing it
  would change reviews and the `seller_defect_rate` KPI, so it is left as is and documented.
- **Phase 5A value.** Customer value at T stays merchandise before refunds, an approved 5A definition.
  `refunded_ts` would now allow a dated refund adjustment, but that needs a separate decision.
- **Legacy rows are less precise historically.** They still count later-rejected requests at
  historical snapshots. Only regenerated data (schema 2.1.0) is exact.
- **One delay shape.** Delays are uniform, as before. The config validates
  `distribution: uniform` only.
