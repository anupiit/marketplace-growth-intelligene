# Marketplace Growth & Intelligence Platform — Technical Architecture

Status: **Phase 5C (seller-risk machine learning) complete**, awaiting approval. See [SELLER_RISK_ML.md](SELLER_RISK_ML.md). Phase 5B: [RETURN_LIFECYCLE.md](RETURN_LIFECYCLE.md), [MIGRATIONS.md](MIGRATIONS.md).
Details: [DATA_GENERATION.md](DATA_GENERATION.md), [DATA_LOADING.md](DATA_LOADING.md), [DATA_MART.md](DATA_MART.md), [CUSTOMER_ANALYTICS.md](CUSTOMER_ANALYTICS.md).

---

## 1. Goals and non-goals

**Goals**

- A reproducible analytics platform over ≥100,000 marketplace orders (customers, sellers, products,
  orders, payments, sessions, returns, shipments).
- A PostgreSQL analytical database with a clean **core** (normalized, constraint-enforced) layer and a
  **mart** (star schema) layer for BI and the AI agent.
- 17 formally defined KPIs ([config/kpi_definitions.yaml](../config/kpi_definitions.yaml)), each with
  its business meaning, numerator, denominator, grain, NULL handling and edge cases. The schema is
  validated by `mgip.analytics.kpi_catalog`.
- Analyses: retention/cohorts, seller performance and risk, product/pricing, cancellations/returns/SLA.
- Power BI dashboards on top of the mart.
- A LangGraph "AI Business Analyst" that turns natural-language questions into **validated, read-only
  SQL**, runs it, and writes recommendations that are grounded in the rows it got back.

**Non-goals (deliberately excluded to avoid unnecessary complexity)**

- Streaming / real-time ingestion. Batch is enough for this data volume.
- An orchestrator (Airflow/Dagster) or dbt. An ordered SQL runner in Python covers the dependency graph
  at this scale. Both remain straightforward upgrade paths (see §10).
- Multi-tenant auth on the Streamlit app. It is a local or demo tool.

**Integrity principle.** The data is synthetic, so every pattern in it comes from the generator's
documented input assumptions ([config/data_generation.yaml](../config/data_generation.yaml)). No
analytical result is hardcoded anywhere. Reports, dashboards and agent answers only show numbers
computed from the database, and the README says plainly that the findings describe synthetic data.
§6.3 explains what synthetic data can and cannot show.

---

## 2. High-level architecture

```
                        ┌──────────────────────────────────────────────┐
                        │  config/*.yaml  +  .env (secrets)            │
                        │  -> mgip.config.Settings (pydantic-settings)  │
                        └──────────────────────┬───────────────────────┘
                                               │
 ┌───────────────┐   Parquet    ┌──────────────▼───────────┐   COPY    ┌────────────────────────────────┐
 │ 1. generation │ ───────────► │ 2. validation (pandera + │ ────────► │ PostgreSQL                      │
 │ seeded NumPy/ │ data/raw/    │ referential + business   │ 3. load   │  core  (3NF, PK/FK/CHECK)       │
 │ Faker         │ <run_id>/    │ rule checks)             │           │   │  4. transform (sql/marts)    │
 └───────────────┘              └──────────────────────────┘           │   ▼                             │
                                                                        │  mart  (star schema + aggs)    │
                                                                        │  ops   (pipeline runs, agent   │
                                                                        │         audit log)             │
                                                                        └──┬──────────┬───────────┬──────┘
                                                5. quality (sql/quality)   │          │           │
                                                                            │          │           │
              ┌─────────────────────────────────────┐   SQLAlchemy (app)    │          │           │
              │ 6. analytics + ml (pandas/sklearn)  │ ◄─────────────────────┘          │           │
              │  -> reports/figures, mart.*_scores  │ ─── writes scores back ─────────►│           │
              └─────────────────────────────────────┘                                  │           │
                                                                     Npgsql (bi_reader)│           │
              ┌─────────────────────────────────────┐ ◄────────────────────────────────┘           │
              │ 7a. Power BI Desktop (Import mode)  │                                              │
              └─────────────────────────────────────┘                                              │
              ┌─────────────────────────────────────┐  SQLAlchemy (agent_reader, read-only)        │
              │ 7b. Streamlit UI -> LangGraph agent │ ◄────────────────────────────────────────────┘
              │      -> LLM provider (configurable) │
              └─────────────────────────────────────┘
```

### How the components communicate

| From → To | Mechanism | Credentials / role | Notes |
|---|---|---|---|
| Generator → files | Parquet via PyArrow (schema contract in `mgip.generation.schema`) | n/a | `data/raw/<run_id>/` plus `manifest.json` (seed, profile, row counts, config hash, per-file SHA-256) |
| Python → PostgreSQL (load) | SQLAlchemy 2 + psycopg 3 `COPY` | `mgip_app` (owner of `core`, `mart`, `ops`) | One transaction per load; fails atomically |
| Python → PostgreSQL (transform) | Ordered `.sql` files executed by `mgip.pipeline` | `mgip_app` | Idempotent `DROP … / CREATE …` |
| Python analytics → PostgreSQL | `pandas.read_sql` over SQLAlchemy | `mgip_app` | ML scores are written back to `mart` so Power BI and the agent can use them |
| Power BI → PostgreSQL | Built-in PostgreSQL connector (Npgsql), **Import** mode | `mgip_bi` (SELECT on `mart` only, read-only) | 100k orders fits comfortably in Import mode, and Import is faster than DirectQuery |
| Streamlit → LangGraph | In-process Python call | n/a | UI holds no DB or LLM logic |
| LangGraph → PostgreSQL | SQLAlchemy | `mgip_agent` (SELECT on `mart` only; role-level `default_transaction_read_only=on`, `statement_timeout`) | Defense in depth, see §7 |
| LangGraph → LLM | LangChain `init_chat_model(provider, model)` | API key from env | Provider and model are switchable via `LLM_PROVIDER` / `LLM_MODEL` |
| Agent → audit log | Insert into `ops.agent_query_log` | `mgip_app` (separate engine) | The agent role itself can never write |

---

## 3. Repository structure

```
.
├── README.md
├── pyproject.toml                 # deps, extras, ruff/pytest/mypy config, CLI entry point
├── .env.example                   # every config key; copy to .env
├── docker-compose.yml             # PostgreSQL 16 (+ init script)
├── docker/postgres/init/          # roles, schemas, grants (runs on first container start)
├── config/
│   ├── data_generation.yaml       # generator profiles + documented behavioral assumptions
│   ├── kpi_definitions.yaml       # single source of truth for KPI semantics + attribution rules
│   └── seller_risk_rules.yaml     # rule-based seller risk thresholds (policy, not a model)
├── data/                          # git-ignored
│   ├── raw/<run_id>/              # generated Parquet + manifest.json
│   ├── processed/                 # validation reports
│   └── exports/                   # optional CSV extracts
├── sql/
│   ├── ddl/                       # core + ops schema DDL (tables, PK/FK/CHECK, indexes)
│   ├── marts/                     # NN_*.sql star-schema builds, executed in order
│   ├── kpis/                      # one view per KPI family (mart.v_kpi_*)
│   └── quality/                   # assertion queries: each must return 0 rows
├── src/mgip/
│   ├── config/                    # Settings, logging setup
│   ├── db/                        # engine factory (per role), SQL file runner, COPY helpers
│   ├── generation/                # synthetic data entities + orchestration
│   ├── validation/                # pandera schemas, referential and business-rule checks
│   ├── pipeline/                  # load -> transform -> quality, run tracking
│   ├── analytics/                 # KPI, cohort, seller, product, fulfillment analyses
│   ├── ml/                        # churn propensity, seller risk scoring
│   ├── viz/                       # matplotlib/seaborn chart helpers (consistent styling)
│   ├── agent/                     # LangGraph state, nodes, SQL guard, semantic layer, prompts
│   ├── cli.py                     # `mgip generate|validate|load|transform|quality|analyze`
│   └── healthcheck.py             # environment + DB role verification
├── app/                           # Streamlit AI analyst UI
├── powerbi/                       # .pbix, theme JSON, DAX measure catalog, screenshots
├── notebooks/                     # exploratory only; nothing production depends on notebooks
├── reports/figures/               # generated charts (git-ignored)
├── tests/
│   ├── unit/                      # no DB/LLM needed
│   └── integration/               # marked `integration`, need a running PostgreSQL
└── docs/
    └── ARCHITECTURE.md            # this file
```

### Module responsibilities

| Module | Responsibility | Must NOT |
|---|---|---|
| `mgip.config` | Load and validate settings from env/.env; configure logging | Contain business logic |
| `mgip.db` | Create engines per role, run SQL files in order, bulk `COPY` DataFrames | Know about specific tables |
| `mgip.generation` | Produce reproducible synthetic DataFrames from a seed and a profile | Touch the database |
| `mgip.validation` | Check schema, types, nullability, ranges, FK integrity and temporal rules; emit a report | Modify data silently |
| `mgip.pipeline` | Orchestrate load, transform and quality steps; record `ops.pipeline_runs` | Generate data |
| `mgip.analytics` | Compute KPIs and analyses from `mart` and return DataFrames | Hardcode results or thresholds without config |
| `mgip.ml` | Train and evaluate models with time-based splits; persist scores and metrics | Report metrics it didn't compute |
| `mgip.viz` | Chart builders that take DataFrames and return Figures | Query the database |
| `mgip.agent` | LangGraph workflow: intent, schema context, SQL generation, guard, execute, analyze, answer | Execute any SQL that skipped the guard |
| `app/` | Streamlit presentation layer | Contain SQL or prompts |

---

## 4. Data model

### 4.1 Schemas

| Schema | Purpose | Owner | Readers |
|---|---|---|---|
| `core` | Cleaned, normalized source-of-truth tables with full constraints | `mgip_app` | `mgip_app` |
| `mart` | Star schema, aggregates, KPI views, ML scores | `mgip_app` | `mgip_bi`, `mgip_agent` |
| `ops` | `pipeline_runs`, `data_quality_results`, `schema_migrations` (Phase 3); `agent_query_log` (Phase 7) | `mgip_app` | `mgip_app` |

I dropped a separate `raw`/`staging` schema on purpose. The Parquet files under `data/raw/<run_id>/`
already are the immutable raw layer, and validation runs before load. Adding another schema would only
duplicate data.

### 4.2 Core tables (`core`)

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

### 4.3 Mart (`mart`) — star schema for Power BI and the agent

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
| `v_kpi_*`, `v_kpi_summary` | views | KPI families + one row per KPI (implemented in Phase 4, see DATA_MART.md) |
| `seller_risk_scores`, `customer_churn_scores` | ML output (Phase 5) | seller / customer, with `model_version` and `scored_at` |

Power BI relates every fact to the dimensions through single-direction, many-to-one relationships on
surrogate-free natural keys. The IDs are already clean integers, so surrogate keys would add complexity
without any benefit.

### 4.4 Conversion attribution (sessions → orders)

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

---

## 5. Data pipeline

| Step | Command (planned) | Input → Output | Failure behavior |
|---|---|---|---|
| 1. Generate | `mgip generate --profile full` | config + seed → `data/raw/<run_id>/*.parquet`, `manifest.json` | Fails if a profile is invalid |
| 2. Validate | `mgip validate --run-id …` | Parquet → `data/processed/<run_id>/validation_report.json` | Non-zero exit on any error-level violation; nothing gets loaded |
| 3. Load | `mgip load --run-id …` | Parquet → `core.*` (truncate + `COPY` in FK order, single transaction) | Rolls back completely; `ops.pipeline_runs.status='failed'` |
| 4. Transform | `mgip transform` | `core` → `mart` (runs `sql/marts/NN_*.sql`, then `sql/kpis/*.sql`) | Rolls back per file set; logs the failing file |
| 5. Quality | `mgip quality` | `sql/quality/*.sql` → `ops.data_quality_results` | Non-zero exit if any assertion returns rows (e.g. mart GMV ≠ core GMV) |
| 6. Analyze | `mgip analyze` | `mart` → `reports/figures/*`, `mart.*_scores` | Logs and skips nothing silently |
| — | `mgip run-all --profile full` | Steps 1–5 | Stops at the first failing step |

Reproducibility: the same `profile` + `RANDOM_SEED` + config hash produces byte-identical Parquet. The
`manifest.json` records all three, and `ops.pipeline_runs` stores the `run_id`.

### Volume (`full` profile, configurable)

~100,000 orders, ~240k order items, ~35k customers, ~1,200 sellers, ~8,000 products, ~2.5M sessions
(roughly 4% conversion), ~50k reviews, plus payments, shipments and returns. Actual counts for each run
are recorded in its `manifest.json`. Everything loads in well under a
minute via `COPY`. The `dev` profile is about 10% of that size, for fast iteration and tests.

---

## 6. Analytics and ML scope

| Area | Analyses | Main mart sources |
|---|---|---|
| KPIs | All entries in `kpi_definitions.yaml`, by day/month and by dimension | `agg_daily_kpis`, `fct_*` |
| Retention | Monthly acquisition cohorts, retention curves, repeat purchase rate, time between orders, historical CLV | `agg_customer_cohorts`, `fct_orders` |
| Sellers | Scorecard (GMV, cancellation, late shipment, return, defect rate), Pareto concentration, risk tiering | `agg_seller_monthly`, `fct_shipments` |
| Product & pricing | Category mix, margin distribution, discount depth vs. conversion/return, price-band analysis | `fct_order_items`, `dim_product` |
| Fulfillment | SLA attainment by carrier/method/region, delivery-time distribution, cancellation and return reasons | `fct_shipments`, `fct_returns`, `fct_orders` |
| ML | (a) customer churn propensity (logistic regression / gradient boosting, time-based split); (b) seller risk prediction (§6.2) | features from `mart` |

ML rules: time-based train/test splits only (no leakage), a baseline model always reported next to the
real one, and the metrics written to `reports/` are produced by the code at run time.

### 6.1 KPI catalog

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

Changes from the Phase 1 draft, made in this review:

- `nmv` added.
- `net_revenue` redefined as platform commission revenue, because it previously overlapped with NMV.
- `marketplace_commission_revenue` replaced by `take_rate`.
- `repeat_purchase_rate` became `repeat_purchase_rate_90d`, which controls for right-censoring.
- `customer_lifetime_value_12m` renamed `customer_nmv_12m`, so the name says what is actually measured.
- `seller_defect_rate` now includes negative verified reviews.

**Maturity rules.** Metrics that depend on events after the order (returns, refunds, repeat
purchases, retention, 12-month value) either restrict their denominator to fully observed units or
return NULL for immature cells. This keeps recent periods from looking artificially good.

### 6.2 Seller risk: rule-based classification vs ML prediction

The two are deliberately separate artifacts with different purposes. Neither is presented as ground
truth about real sellers.

| | Rule-based classification | ML-based prediction |
|---|---|---|
| **Question** | Is this seller *currently* breaching policy thresholds? | How likely is this seller to *become* high-risk in the next 90 days? |
| **Output** | `risk_tier` ∈ {`insufficient_data`, `low`, `medium`, `high`} plus the list of breached rules | `risk_probability` ∈ [0, 1], `model_version`, top feature contributions |
| **Configuration** | [config/seller_risk_rules.yaml](../config/seller_risk_rules.yaml) (thresholds, window, min volume) | model hyperparameters in code; the feature list is versioned |
| **Inputs** | Trailing 90-day `seller_defect_rate`, seller cancellation rate, late-handling rate, seller-fault return rate, average verified rating, line volume. All are computed with the KPI catalog definitions. | As-of-snapshot features using **only data before the snapshot date**: trailing 30/90-day versions of the rule inputs, their trends (30d vs 90d), tenure, tier, category mix, price level, order volume and its growth, review count. |
| **Target label** | None (deterministic policy) | `y = 1` if, in the 90 days *after* the snapshot, the seller's rule-based tier is `high`. Sellers with `insufficient_data` in the label window are excluded, not labeled 0. |
| **Method** | Ordered rules: `insufficient_data` if volume < `min_lines`; else `high` if any metric breaches its high threshold; else `medium` if any breaches medium; else `low`. | Baselines: (1) the current rule-based tier used as the predictor, (2) the previous-window defect rate. Models: logistic regression (interpretable), then gradient boosting. Monthly snapshots form a seller × month panel. |
| **Evaluation** | It isn't "accurate" or "inaccurate", because it is a policy. Validation consists of: unit tests for every rule boundary; tier distribution and month-to-month tier stability; a check that every tier assignment lists its triggering metrics; sensitivity of tier counts to ±20% threshold changes. | Time-based split (train on earlier snapshots, test on the latest, with a 90-day gap so label windows don't overlap). Metrics: PR-AUC (primary, because classes are imbalanced), ROC-AUC, precision@k (k = sellers a review team could inspect), Brier score and calibration curve. The model must beat both baselines on the test split to be reported as useful. |
| **Limitations** | Thresholds are policy choices, not learned or benchmarked. Hard cut-offs mean a seller at 11.9% vs 12.1% defect rate gets a different tier. Ignores trend and seasonality. Small-volume sellers are noisy even above `min_lines`. | The label is derived from the same metrics as the features, so autocorrelation flatters the scores. Only ~1,200 sellers, and panel rows of one seller are correlated. Class imbalance. Feedback loops in a real deployment (interventions change outcomes) aren't modeled. On synthetic data, performance mostly measures how strongly the generator's latent seller quality drives outcomes (§6.3). |

Rule-based tiers are implemented in `mart.seller_risk_rule_tiers` (Phase 4). They are strictly point-in-time:
historical snapshots use only events observed before the snapshot. Out-of-stock defects are charged only on
single-seller orders, and the handling clock starts when the order is shippable (see DATA_MART.md). The ML
label and features must reuse these as-of definitions.

Both outputs land in `mart.seller_risk_scores` with columns that keep them apart (`rule_tier`,
`rule_reasons`, `ml_probability`, `ml_model_version`, `snapshot_date`). Power BI and the agent show
them as separate fields, and the agent's prompt forbids presenting `ml_probability` as a certainty.

### 6.3 Synthetic data limitations

All data is produced by a seeded generator from the assumptions in `config/data_generation.yaml`.
Consequences:

- **Correlations are designed, not discovered.** If the generator makes low-quality sellers ship late
  and get more returns, the analysis will "find" that relationship. The finding confirms the
  generator's assumptions and is not evidence about any real marketplace.
- **Model performance does not show real-world predictive power.** PR-AUC, ROC-AUC or precision@k on
  synthetic data measure how recoverable the generator's latent variables (e.g. seller quality, customer
  purchase propensity) are under its noise settings. Real data brings confounding, missing values,
  measurement error, concept drift, strategic behavior (fraud, gaming of metrics), and interventions
  that change outcomes, none of which are fully represented here.
- **Absolute levels are illustrative.** Conversion rates, AOV, return rates and SLA attainment
  reflect the configured parameters, not industry benchmarks.
- **Effect sizes and recommendations are hypotheses.** Any recommendation (from analyses or the AI
  agent) is phrased as a hypothesis to test, for example with an A/B test on real data, and never as
  an expected business improvement.

What the synthetic data *does* validate: the correctness of pipelines, constraints, KPI logic and
attribution rules; reproducibility; dashboard and agent behavior; and that the methodology (time-based
splits, baselines, maturity filters) is implemented correctly.

Enforcement: every report and dashboard page carries a "synthetic data" label. Model reports print the
caveat above next to their metrics. The agent's answer schema includes a mandatory `caveats` field
that states the data is synthetic.

---

## 7. AI Business Analyst (LangGraph)

### 7.1 Graph

```
          ┌──────────────┐
question ─► classify      │── out_of_scope / unsafe ──► refuse_politely ──► END
          └──────┬───────┘
                 ▼
          ┌──────────────┐  semantic layer: curated tables, columns, joins and KPI
          │ build_context│  definitions (generated from the mart + kpi_definitions.yaml)
          └──────┬───────┘
                 ▼
          ┌──────────────┐
          │ generate_sql │◄────────────────┐  (max AGENT_MAX_SQL_RETRIES)
          └──────┬───────┘                 │
                 ▼                         │ error message fed back
          ┌──────────────┐  reject         │
          │ validate_sql │─────────────────┤
          └──────┬───────┘                 │
                 ▼                         │
          ┌──────────────┐  DB error       │
          │ execute_sql  │─────────────────┘
          └──────┬───────┘
                 ▼
          ┌──────────────┐  deterministic pandas summary: totals, shares,
          │ analyze      │  period-over-period deltas (no LLM arithmetic)
          └──────┬───────┘
                 ▼
          ┌──────────────┐  structured output: answer, key_numbers[], recommendations[],
          │ write_answer │  caveats[]; every key number must trace to a result cell
          └──────┬───────┘
                 ▼
          ┌──────────────┐
          │ verify_claims│── mismatch ──► write_answer (once) ──► else return with warning
          └──────┬───────┘
                 ▼
         log to ops.agent_query_log ──► END
```

State (`TypedDict`): `question`, `intent`, `schema_context`, `sql`, `sql_attempts`, `validation_error`,
`result_df` (bounded), `analysis`, `answer`, `trace_id`.

### 7.2 SQL safety layers (defense in depth)

1. **Database role.** `mgip_agent` only has `USAGE` on `mart` and `SELECT` on its objects. No access
   to `core` or `ops`, and no write privileges anywhere.
2. **Session settings.** At the role level: `default_transaction_read_only = on`,
   `statement_timeout`, `search_path = mart`. The engine also opens every transaction read-only.
3. **AST validation** with `sqlglot` (PostgreSQL dialect):
   - exactly one statement, and the root must be `SELECT` (CTEs allowed);
   - no DDL, DML, `COPY`, `SET`, `CALL`, `DO`, or `INTO`;
   - every referenced table must be in the allowlisted schemas (`AGENT_ALLOWED_SCHEMAS`);
   - a function denylist (`pg_sleep`, `pg_read_file`, `lo_*`, `dblink*`, `pg_terminate_backend`,
     `set_config`, …).
4. **Result bounds.** A `LIMIT` of `AGENT_MAX_ROWS` is injected or tightened, and the fetch is capped
   again in Python.
5. **Audit.** Every question, SQL attempt, validation verdict, row count, latency and model name goes
   to `ops.agent_query_log`, written by the app role.
6. **Prompt-injection hygiene.** Data values from query results are passed to the LLM as clearly
   delimited data, never as instructions, and the system prompt says so.

### 7.3 Evidence-based answers

- The LLM never calculates. `analyze` computes the derived numbers with pandas, and the LLM only
  explains them.
- `verify_claims` checks that every value in `key_numbers` matches a cell in the result set or in the
  deterministic analysis (with a rounding tolerance).
- The UI always shows the SQL, the result table, and a chart next to the narrative, so a user can check
  every claim.
- Recommendations have to cite the evidence they rely on and be labeled as hypotheses to test, not
  guaranteed outcomes.

### 7.4 LLM provider abstraction

`mgip.agent.llm.get_chat_model()` wraps `langchain.chat_models.init_chat_model(model=LLM_MODEL,
model_provider=LLM_PROVIDER, temperature=…, timeout=…, max_retries=…)`. Supported providers ship as
pip extras: `anthropic` (default), `openai`, `ollama` (local, no API key). Switching providers is a
change to `.env` only, with no code changes.

---

## 8. Power BI

- **Connection:** Get Data → PostgreSQL database, server `localhost:${POSTGRES_PORT}`, database
  `${POSTGRES_DB}`, user `mgip_bi`, **Import** mode, tables from `mart` only.
- **Model:** star schema exactly as in §4.3. Mark `dim_date` as the date table. DAX measures are
  documented in `powerbi/measures.md` and named the same as the KPI IDs.
- **Pages:** Executive Overview · Funnel & Traffic · Customers & Retention · Seller Performance & Risk ·
  Product & Pricing · Fulfillment, Cancellations & Returns.
- **Reconciliation:** each headline measure is checked against the matching `mart.v_kpi_*` view (done
  in Phase 6), so the BI numbers and the SQL numbers provably agree.

---

## 9. Configuration, logging, errors, testing

- **Settings:** `pydantic-settings` reads `.env` and validates it at startup. Secrets are `SecretStr`
  and never get logged. LLM keys are only required when the agent starts, so the data pipeline runs
  without them.
- **Logging:** stdlib `logging` configured once (`mgip.config.logging`), in text or JSON format, with
  `run_id`/`trace_id` in records where available.
- **Errors:** a small exception hierarchy (`MgipError` → `ConfigError`, `DataValidationError`,
  `PipelineError`, `UnsafeSQLError`). CLI commands map these to non-zero exit codes with readable
  messages.
- **Tests:**
  - unit: settings, generator determinism and distributions, validators, SQL guard (a large table of
    attack strings), KPI formulas on tiny fixtures, agent nodes with a fake LLM;
  - integration (`-m integration`): load → transform → quality on the `dev` profile against Docker
    PostgreSQL; agent role privilege checks.
- **Quality tooling:** ruff (lint + format), mypy, pytest-cov, pre-commit.

---

## 10. Key architectural decisions

| Decision | Chosen | Alternatives considered | Why |
|---|---|---|---|
| Layering | `core` + `mart` + `ops` | raw/staging/intermediate/mart | Parquet already is the raw layer; fewer layers are easier to maintain |
| Transform tool | Ordered SQL files + Python runner | dbt, Airflow | No extra tooling at this scale; can move to dbt later because the SQL files are already modular |
| DB driver | psycopg 3 + SQLAlchemy 2 | psycopg2 | Modern, fast `COPY`, maintained |
| Validation | pandera + explicit relational checks | Great Expectations | Lightweight, code-first, testable |
| Power BI mode | Import | DirectQuery | Small data, full DAX, fast visuals |
| Agent DB access | Dedicated read-only role + AST guard | Prompt-only restrictions | Prompts aren't a security boundary; the database is |
| Agent arithmetic | pandas, not the LLM | LLM computes | LLMs make arithmetic slips, and deterministic numbers can be verified |
| LLM integration | `init_chat_model` with pip extras | Hand-written per-provider clients | One code path for every provider |
| Enums | `TEXT` + `CHECK` | PostgreSQL `ENUM` | Easier to evolve; friendlier for BI and LLMs |
| Containers | Docker for PostgreSQL only | Full containerized stack | Power BI Desktop runs on the Windows host anyway; Python stays native for easy debugging |

---

## 11. Development roadmap

| Phase | Deliverable | Exit criteria |
|---|---|---|
| 1. Architecture & scaffolding (done) | This document, repo structure, config, DB roles, healthcheck, KPI catalog schema, attribution reference implementation | `pytest` passes; `python -m mgip.healthcheck` is green |
| 2. Synthetic data generation (done) | `mgip.generation`, `mgip generate` CLI, profiles, manifest, 191 quality checks | Byte-identical output for a given seed; ~100k orders in `full`; all checks pass |
| 3. Validation + DB load (done) | `mgip validate`/`load`, pandera + 260 checks, `sql/ddl`, COPY loader, `ops` monitoring | Bad data is rejected with a clear report; load is atomic and idempotent (verified by integration tests) |
| **4. Mart + KPIs + quality** (done) | `sql/marts`, `sql/kpis`, `sql/quality/mart`, `mgip transform`/`quality`, Python KPI reference | 17 mart + 9 core assertions return 0 rows; all 17 KPIs match the independent reference on DEV and FULL; point-in-time leakage test; FULL transform 34–39 s |
| 5A. Customer analytics (done) | RFM / segments / churn states and labels / value / behaviour in the mart, `mgip analyze customers` | Exact SQL-Python parity on DEV and FULL; point-in-time leakage test; no model trained |
| 5B. Return lifecycle (done) | Dated return lifecycle (generator 0.2.0, schema 2.1.0, migration 004); seller-risk component (c) judged on observable rejections | Pre-existing columns identical seed-for-seed; leakage tests on future rejection/refund/request; all-column seller-risk parity; Phase 4 KPIs and 5A outputs unchanged |
| 5C. Seller-risk ML (done) | Point-in-time features and labels in the mart, chronological purged split, rule/majority baselines, LR + RF, calibration, registry (migration 005), `mgip ml train/predict` | SQL/Python feature and label parity; leakage and cutoff tests; seller-clustered bootstrap vs the rule baseline; reproducible ids and predictions |
| 5. Analytics + ML (remaining) | Cohort, seller, product, fulfillment analyses; churn and seller-risk models | Figures generated by the CLI; metrics computed and reported with baselines |
| 6. Power BI | `.pbix`, DAX catalog, screenshots | Measures reconcile with `v_kpi_*` views |
| 7. AI Business Analyst | LangGraph agent, SQL guard, Streamlit app, audit log | Guard test suite passes; agent role cannot write; a golden-question eval set passes |
| 8. Hardening & presentation | CI (GitHub Actions), README walkthrough, demo GIF | Clean checkout → `run-all` → dashboards and agent work end to end |
