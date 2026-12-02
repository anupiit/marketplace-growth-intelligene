# Marketplace Growth & Intelligence Platform — Technical Architecture

This document describes the architecture of the final system. Details live in the component
documents: [DATA_PLATFORM.md](DATA_PLATFORM.md), [AI_ANALYST.md](AI_ANALYST.md),
[AGENT_SQL_SECURITY.md](AGENT_SQL_SECURITY.md), [CUSTOMER_ANALYTICS.md](CUSTOMER_ANALYTICS.md),
[SELLER_RISK_ML.md](SELLER_RISK_ML.md), [POWERBI.md](POWERBI.md), [OPERATIONS.md](OPERATIONS.md)
and [EVALUATION.md](EVALUATION.md).

Not done by the implementer: opening and refreshing the report in Power BI Desktop, and any
live-LLM evaluation.

---

## 1. Goals and non-goals

**Goals**

- A reproducible analytics platform over ≥100,000 marketplace orders (customers, sellers, products,
  orders, payments, sessions, returns, shipments).
- A PostgreSQL analytical database with a clean **core** (normalized, constraint-enforced) layer and a
  **mart** (star schema) layer for BI and the AI agent.
- 17 formally defined KPIs ([config/kpi_definitions.yaml](../config/kpi_definitions.yaml)), each with
  its business meaning, numerator, denominator, grain, NULL handling and edge cases. The schema is
  validated by `mgip.analytics.kpi_catalog` ([DATA_PLATFORM.md](DATA_PLATFORM.md#the-17-governed-kpis)).
- Analyses: retention/cohorts, seller performance and risk, product/pricing, cancellations/returns/SLA.
- Power BI dashboards on top of the mart.
- A LangGraph "AI Business Analyst" that reads a question into a structured intent, runs only
  **approved, validated, read-only query templates**, computes every number in code and verifies the
  wording against that evidence ([AI_ANALYST.md](AI_ANALYST.md)).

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
                                                                        │  ops   (pipeline runs, loads,  │
                                                                        │         agent grants)          │
                                                                        └──┬──────────┬───────────┬──────┘
                                                5. quality (sql/quality)   │          │           │
                                                                            │          │           │
              ┌─────────────────────────────────────┐   SQLAlchemy (app)    │          │           │
              │ 6. analytics + ml (pandas/sklearn)  │ ◄─────────────────────┘          │           │
              │  -> reports/, mart.ml_* registry    │ ─── writes predictions ─────────►│           │
              └─────────────────────────────────────┘                                  │           │
                                                                     Npgsql (mgip_bi)  │           │
              ┌─────────────────────────────────────┐ ◄────────────────────────────────┘           │
              │ 7a. Power BI Desktop (Import mode)  │                                              │
              └─────────────────────────────────────┘                                              │
              ┌─────────────────────────────────────┐  SQLAlchemy (mgip_agent, read-only)          │
              │ 7b. Streamlit app -> AI analyst     │ ◄────────────────────────────────────────────┘
              │      -> LLM provider (configurable) │
              └─────────────────────────────────────┘
```

### How the components communicate

| From → To | Mechanism | Credentials / role | Notes |
|---|---|---|---|
| Generator → files | Parquet via PyArrow (schema contract in `mgip.generation.schema`) | n/a | `data/raw/<run_id>/` plus `manifest.json` (seed, profile, row counts, config hash, per-file SHA-256) |
| Python → PostgreSQL (load) | SQLAlchemy 2 + psycopg 3 `COPY` | `mgip_app` (owner of `core`, `mart`, `ops`) | One transaction per load; fails atomically |
| Python → PostgreSQL (transform) | Ordered `.sql` files executed by `mgip.pipeline` | `mgip_app` | Idempotent `DROP … / CREATE …` |
| Python analytics → PostgreSQL | `pandas.read_sql` over SQLAlchemy | `mgip_app` | ML predictions are written to the `mart.ml_*` registry and exposed to Power BI through `bi_*` views |
| Power BI → PostgreSQL | Built-in PostgreSQL connector (Npgsql), **Import** mode | `mgip_bi` (SELECT on `mart` only, read-only) | 100k orders fits comfortably in Import mode, and Import is faster than DirectQuery |
| Streamlit → backend facade | In-process Python call (`mgip.app.services.backend`) | n/a | UI holds no SQL, credentials or KPI arithmetic |
| Semantic service → PostgreSQL | 59 approved templates → sqlglot validator → read-only executor (SQLAlchemy/psycopg) | `mgip_agent` (column-level allowlist; read-only transaction; `statement_timeout`) | Defense in depth, see [AGENT_SQL_SECURITY.md](AGENT_SQL_SECURITY.md) |
| LangGraph → LLM | Official `anthropic` SDK (`messages.parse`, structured outputs) behind `LlmGateway` | API key from `.env` (`SecretStr`) | Model via `LLM_MODEL`; offline `FakeGateway` for tests and guided mode |
| Agent → audit log | Append-only JSONL `logs/agent_audit.jsonl` (rotated at 10 MB, 5 backups) | n/a (local file) | Question hash only, credential scrubbing; the agent role never writes to the database |


### 2a. Platform dependency map

```
config/*.yaml + .env ──► Settings (pydantic-settings, SecretStr)
                                   │
mgip generate (seeded NumPy, Parquet + manifest, dataset_fingerprint)
  └─► mgip validate (pandera + relational/business checks, report required by load)
        └─► mgip load (mgip_app, one transaction, COPY → core)
              └─► mgip transform (one transaction: mart dims/facts/aggs, KPI views, customer + seller
                  risk marts, bi_* views, agent views, 27 mart assertions, agent grants; rolls back on failure)
                    ├─► mgip quality (core + mart assertions) / mgip healthcheck
                    ├─► mgip analyze customers · mgip ml train / predict (registry in mart)
                    ├─► Power BI (mgip_bi, Import, mart.bi_* + KPI views; reconcile.py 17/17)
                    └─► SQL executor (mgip_agent: allowlisted columns, validated SQL, read-only, timeout, caps)
                          └─► semantic service (KPI catalog + business catalog + 59 templates)
                                └─► analysis (exact Decimal ops, decomposition) → evidence
                                      └─► verify + compose (placeholders, caveats, disclaimer, fallback)
LlmGateway (Anthropic | Gemini | Fake) ─► LangGraph: validate → intent → resolve → templates → analysis → narrate → verify
                                      └─► AgentResponse + JSONL audit (logs/agent_audit.jsonl)
Streamlit (127.0.0.1) ─► AnalystBackend ─► (semantic service via the runtime wiring | Analyst)
```

The end-to-end test `tests/integration/test_e2e_platform.py` exercises this whole chain on the test
database, from the seeded generator to a verified answer rendered by the Streamlit analyst screen.

---

## 3. Repository structure


```
.
├── README.md, pyproject.toml, .env.example, docker-compose.yml, .pre-commit-config.yaml
├── docker/postgres/init/          # roles, schemas, grants (first container start)
├── config/                        # data_generation, kpi_definitions, seller_risk_rules, seller_risk_ml,
│                                  # customer_analytics, agent_allowlist, agent_business_catalog,
│                                  # agent_query_templates/ (59), insight_rules (+ v1)
├── sql/
│   ├── ddl/                       # core + ops DDL and versioned migrations 001–006
│   ├── rollback/                  # manual rollback scripts (004, 006)
│   ├── marts/, kpis/              # star schema, aggregates, customer + risk + ML objects, v_kpi_* views
│   ├── bi/, agent/                # Power BI presentation views, AI-analyst context views
│   └── quality/core, quality/mart # 9 core + 27 mart assertions (each must return 0 rows)
├── src/mgip/
│   ├── config/, db/, generation/, validation/, pipeline/, utils/, viz/
│   ├── analytics/                 # KPI catalog loader, attribution and KPI references, customer analytics
│   ├── ml/seller_risk/            # features, training, registry, prediction
│   ├── agent/                     # sql/ (security), semantic/ (catalog, templates), analysis/ + verify + compose,
│   │                              # llm/ + graph/ + audit (gateway, workflow), intel/ (insights, diagnosis, follow-ups, summary)
│   ├── app/                       # Streamlit app: main, screens, components, services
│   ├── eval/                      # evaluation harnesses
│   ├── cli.py                     # `mgip init-db|generate|validate|load|transform|quality|analyze|ml|app|healthcheck`
│   └── healthcheck.py
├── powerbi/                       # MGIP.pbip (generated) and build/ (generator, source check, reconciliation)
├── eval/                          # evaluation config, datasets, ground truth, selected result runs
├── reports/                       # generated customer and ML reports
├── scripts/demo_offline.py
├── tests/unit, tests/integration  # `-m integration` (test DB) and `-m dataset` (loaded FULL DB)
└── docs/                          # see the documentation table in README.md
```

Generated data (`data/`), trained models (`models/`) and the audit log (`logs/`) are git-ignored.

### Module responsibilities

| Module | Responsibility | Must NOT |
|---|---|---|
| `mgip.config` | Load and validate settings from env/.env; configure logging | Contain business logic |
| `mgip.db` | Create engines per role, run SQL files in order, bulk `COPY` DataFrames | Know about specific tables |
| `mgip.generation` | Produce reproducible synthetic DataFrames from a seed and a profile | Touch the database |
| `mgip.validation` | Check schema, types, nullability, ranges, FK integrity and temporal rules; emit a report | Modify data silently |
| `mgip.pipeline` | Orchestrate load, transform and quality steps; record `ops.pipeline_runs` | Generate data |
| `mgip.analytics` | KPI catalog, independent Python references, customer analytics | Hardcode results or thresholds without config |
| `mgip.ml` | Train and evaluate the seller-risk models with chronological splits; registry; prediction | Report metrics it didn't compute |
| `mgip.agent` | Approved-template query path, exact analysis, verification, LLM gateway, LangGraph workflow, advanced business intelligence | Execute SQL outside the validated template path |
| `mgip.app` | Streamlit presentation layer over the backend facade | Contain SQL, credentials or KPI arithmetic |
| `mgip.eval` | Offline evaluation harnesses and the locked live stages | Use model output as ground truth |

---

## 4. Data model

| Schema | Purpose | Owner | Readers |
|---|---|---|---|
| `core` | Normalized source-of-truth tables (11) with PK, FK, UNIQUE and CHECK constraints | `mgip_app` | `mgip_app` |
| `mart` | Star schema, aggregates, KPI views, customer and seller-risk objects, ML registry, `bi_*` and agent views | `mgip_app` | `mgip_bi` (all), `mgip_agent` (allowlisted objects and columns only) |
| `ops` | Pipeline runs, loads, quality results, schema migrations, agent grants | `mgip_app` | `mgip_app` |

Key modelling choices:
- **Marketplace grain.** One order can contain several sellers, so `seller_id` sits on order items
  and shipments, not on orders; order money is rolled up from lines, never re-joined.
- **Money** is `NUMERIC` (never float) and timestamps are `TIMESTAMPTZ` in UTC.
- **Enumerations** are `TEXT` with `CHECK` constraints.
- **No separate raw schema:** the validated Parquet run is the immutable raw layer.

Tables, grains, constraints, the conversion-attribution rules and the mart objects are documented
in [DATA_PLATFORM.md](DATA_PLATFORM.md).

---

## 5. Data pipeline

`mgip generate` → `mgip validate` → `mgip load` → `mgip transform` → `mgip quality`, then the
optional `mgip analyze customers` and `mgip ml train` / `predict`.
- Generation is seeded and byte-reproducible (`manifest.json`, `dataset_fingerprint`).
- Loading and the mart rebuild each run in **one transaction** and roll back completely on failure.
- 203 generation checks, validation checks, 9 core and 27 mart assertions guard every step.

Commands, volumes and failure behaviour: [DATA_PLATFORM.md](DATA_PLATFORM.md); measured timings:
[OPERATIONS.md](OPERATIONS.md).

---

## 6. Analytics and ML scope

| Area | Analyses | Main mart sources |
|---|---|---|
| KPIs | All entries in `kpi_definitions.yaml`, by day/month and by dimension | `agg_daily_kpis`, `fct_*` |
| Retention | Monthly acquisition cohorts, retention curves, repeat purchase rate, time between orders, historical CLV | `agg_customer_cohorts`, `fct_orders` |
| Sellers | Scorecard (GMV, cancellation, late shipment, return, defect rate), Pareto concentration, risk tiering | `agg_seller_monthly`, `fct_shipments` |
| Product & pricing | Category mix, margin distribution, discount depth vs. conversion/return, price-band analysis | `fct_order_items`, `dim_product` |
| Fulfillment | SLA attainment by carrier/method/region, delivery-time distribution, cancellation and return reasons | `fct_shipments`, `fct_returns`, `fct_orders` |
| ML | Seller-risk prediction (§6.2). A customer churn model was **not** trained: forward churn labels exist for analysis only | features from `mart` |

ML rules: time-based train/test splits only (no leakage), a baseline model always reported next to the
real one, and the metrics written to `reports/` are produced by the code at run time.

### 6.1 KPI catalog

17 KPIs are defined once in [config/kpi_definitions.yaml](../config/kpi_definitions.yaml) and
implemented as `mart.v_kpi_*` views. Every ratio is pooled (Σ numerator / Σ denominator), metrics
that depend on later events use maturity rules (immature cells are NULL, not zero), and the values
are reconciled with an independent Python reference and with Power BI. Definitions, the value-KPI
comparison (GMV, NMV, net revenue, take rate, AOV) and maturity rules:
[DATA_PLATFORM.md](DATA_PLATFORM.md#the-17-governed-kpis).

---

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

Rule-based tiers are implemented in `mart.seller_risk_rule_tiers`. They are strictly point-in-time:
historical snapshots use only events observed before the snapshot. Out-of-stock defects are charged only on
single-seller orders, and the handling clock starts when the order is shippable (see [DATA_PLATFORM.md](DATA_PLATFORM.md#mart-star-schema-and-kpis)). The ML
label and features must reuse these as-of definitions.

As built: rule tiers live in `mart.seller_risk_rule_tiers`; ML predictions in the
`mart.ml_predictions` registry (logistic regression and random forest were trained; logistic
regression was selected). `mart.bi_seller_risk_latest` shows both side by side, as separate fields,
for Power BI. The AI analyst has no approved template for ML probabilities. Details and results:
[SELLER_RISK_ML.md](SELLER_RISK_ML.md).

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
caveat above next to their metrics. Every AI-analyst answer carries the catalog's synthetic-data
caveat and disclaimer; the verifier rejects an answer without them (rules V08, V09).

---

## 7. AI Business Analyst (LangGraph)

The language model only **reads** a question into a structured
intent and **words** an answer with evidence placeholders. Code resolves the intent against the
approved catalog, runs only the 59 approved templates as `mgip_agent` behind the sqlglot validator
and a read-only executor, computes every number with exact decimals, and verifies every displayed
claim. The full architecture, security boundaries and evaluation are described
in [AI_ANALYST.md](AI_ANALYST.md); the security controls in
[AGENT_SQL_SECURITY.md](AGENT_SQL_SECURITY.md); the catalog and templates in
[AGENT_SEMANTIC_LAYER.md](AGENT_SEMANTIC_LAYER.md). It also covers the advanced business-intelligence
capabilities (insights, KPI change diagnosis, follow-up questions, the business performance
summary), which are off by default (`ANALYST_INSIGHTS`).

---

## 8. Power BI

`powerbi/MGIP.pbip` is generated from code (`powerbi/build/build_pbip.py`), Import
mode, connecting as `mgip_bi` to `mart` only. 24 tables, 15 single-direction relationships, 92
explicit measures; pages Executive Overview, Funnel & Traffic, Customer Intelligence, Seller
Performance & Risk, Product & Pricing, Operations & Fulfillment, plus a KPI Check page and seller and
customer drill-through pages. `powerbi/build/reconcile.py` re-expresses the measure logic in SQL and
reconciles all 17 KPIs. Opening and refreshing in Power BI Desktop has not been done by the
implementer. See [POWERBI.md](POWERBI.md) and [POWERBI_MODEL.md](POWERBI_MODEL.md).

---

## 9. Streamlit application

A business-intelligence front end over the approved backend, in `src/mgip/app/`. The app has no SQL, no credentials and no KPI arithmetic of its own:

| Layer | Used for | Interface |
|---|---|---|
| Approved query templates via the read-only executor | every number on every page | `Backend.run(template_id, params)`, which uses `runtime.build_analyst`'s runner: `run_template` as `mgip_agent`, read-only, with timeout and row/byte caps |
| Semantic layer | KPI cards, aliases, breakdowns, unsupported reasons, concepts | `backend.layer` (`kpi_card`, `templates_for`, catalog) |
| Deterministic analysis | values, year-on-year changes, shares, formatting | `ops.kpi_value`, `ops.compare`, `ops.contribution`, `format_value` (in `app/services/views.py`) |
| AI analyst | AI answers | `Analyst.ask` via `Backend.ask` (configured LLM) and `Backend.ask_guided` (offline) |

Run with `mgip app` (http://127.0.0.1:8501; see [OPERATIONS.md](OPERATIONS.md)). Without a key for the configured provider, everything works except plain-English questions; guided questions run the same verified pipeline offline.

### Pages

| Page | Content | Templates |
|---|---|---|
| **Executive Overview** | 8 KPI cards (GMV, NMV, platform net revenue, take rate, orders, AOV, session conversion, on-time SLA) for a year with year-on-year change; monthly trends | `*.total`, `*.monthly` |
| **AI Business Analyst** | *Guided question*: type, KPI, dimension, period, comparison, ranking size. *Ask in plain English*: enabled when an LLM is configured, with example questions. Shows the verified answer, outcome banner, evidence (ids and source templates), definitions, period and filters, limitations and caveats, verification, disclaimer | analyst graph: resolve -> templates -> analysis -> verify |
| **KPI Explorer** | search the 17 KPIs by name or alias; definition, formula, numerator, denominator, NULL handling, minimum population, time basis, breakdowns, filters, edge cases, limitations, caveats, unsupported combinations with reasons, example questions; run any **approved** template through a form generated from the template parameter registry | any of the 59 |
| **Customer Intelligence** | 90-day repeat rate, month-1 retention, 12-month customer NMV; retention curve; month-N retention, repeat rate and customer NMV by cohort; explanatory concepts | `repeat_purchase_rate_90d.*`, `cohort_retention_rate.*`, `customer_nmv_12m.*` |
| **Seller Performance & Risk** | rule-based defect rate (observed) with snapshot trend; highest defect rates with rule tier; seller drill-down (defect rate, tier, window, NMV by category); NMV and on-time rankings; the rule tier vs ML probability explanation and the 90-day target | `seller_defect_rate.*`, `nmv.by_seller`, `nmv.by_top_category`, `on_time_delivery_rate.by_seller` |
| **Business Performance Summary** (only when `ANALYST_INSIGHTS=true`) | six-section summary for a chosen period vs its comparison period, with insights, diagnoses and suggested questions | the same templates through the backend cache; see [AI_ANALYST.md](AI_ANALYST.md#business-performance-summary) |
| **Operations & Fulfilment** | cancellation, return, delivery days and on-time cards with year-on-year change; monthly trends; cancellation-reason contributions; returns by category; on-time by carrier; delivery days by shipping method, with median and P90 | operations templates |

**Not available yet** (shown as labelled panels): RFM segments, purchase occasions, churn and
survival, the risk-tier distribution and ML probabilities. Approved aggregate views exist for these,
but there is **no approved query template** for them. The UI does not work around that with SQL. The
proposed templates are listed on each panel and await approval:
- `customer_segments.*`
- `purchase_occasions.repeat_by_rank`
- `customer_churn.*`
- `seller_risk.tier_distribution`
- `seller_ml_risk.by_seller`

### Design

- **Native components.** Sidebar navigation (`st.navigation`), `st.metric` cards with borders, and
  Altair charts. Light and dark themes follow the viewer's settings.
- **Colour.**
  - Single series use the validated categorical blue; GMV and NMV use slots 1 and 2.
  - Status colours (rule tiers) are always paired with a text label.
  - Metric arrows follow each KPI's approved direction: a falling cancellation rate is green.
- **Charts.** One axis per chart; net revenue gets its own chart rather than a second axis. Axes are
  formatted like the values (%, $, days). Tooltips show the analysis layer's formatted value. Tables sit next to
  the charts.
- **Data states.** NULL, suppressed and censored rows are labelled. Empty selections say "not a value
  of zero".

### State, caching and performance

- **Shared backend.** One backend per server process (`st.cache_resource`) holds the engine wiring
  and an in-memory LRU cache (256 entries, 15-minute expiry) of aggregate template results, keyed by template id and
  validated parameters. Repeated page views do not re-query.
- **Per session.** Only the last analyst response and widget values are kept. There is no
  conversation memory or chat history, nothing is persisted, and questions and credentials are never
  cached.
- **Loading.** Spinners show while the analyst runs. Backend failures show a fixed message (for
  example "The database could not run the query.") and never driver text. Parameter validation
  messages from the semantic layer are shown, because they are the project's own wording.

### Security

- **Imports.** UI modules import no SQLAlchemy, psycopg, `mgip.db`, `mgip.agent.sql`, pipeline or
  sqlglot code. Only `services/backend.py` uses the runtime wiring. A test enforces this.
- **Strings.** There is no SQL text, no `core.` / `ops.` / catalog reference and no customer-level
  field in the UI source. A test enforces this.
- **Queries.** Only the 59 approved templates can be requested; the forms only offer parameters the
  template accepts, and the semantic layer validates them again.
- **HTML.** HTML is rendered only from static CSS, catalog tags and the escaped disclaimer. Database
  text (seller names, categories) is shown as plain text. A test renders a `<script>` seller name and
  checks it.
- **Answers.** Only verified answers are displayed, never an LLM draft. Every outcome is shown
  distinctly.
- **Network.** The server binds to `127.0.0.1`, and usage statistics are off.

### Tests (offline; no database, no LLM, no API calls)

| Suite | Covers |
|---|---|
| `tests/unit/app/test_app_services.py` | full years; KPI cards from verified evidence; NULL, suppressed and censored states; shares use the analysis layer's additivity rule; result cache; guided pipeline (answered and refused); offline gateway; free text without a model, and with a scripted model; errors; all 59 templates reachable |
| `tests/unit/app/test_app_screens.py` | every screen and the full app (AppTest) render with the disclaimer; overview cards; guided answer with evidence and verification; explain-change and ranking routes; unsupported options never offered; plain-English disabled without a model; each non-answer outcome; KPI Explorer search, definitions, supported breakdowns and query run; safe error messages; parameter errors; hostile seller names; session state holds only the last response |
| `tests/unit/app/test_app_security.py` | static checks: imports, SQL text, schema references, customer fields, secrets, HTML sources, localhost binding, no auto-loaded `pages/` folder |

The fake backend (`tests/unit/app/fakes.py`) is the real `AnalystBackend` and analyst graph over a
deterministic runner, so guided answers are genuinely resolved, analysed and verified.

### Screenshots

`docs/screenshots/` holds captures of the running app on the FULL synthetic dataset, taken with
headless Edge at 1440 px: `overview`, `analyst` and `analyst-answer`, `kpis-answer`, `customers`,
`sellers` and `operations`.

### Limitations

- **Missing templates.** The pending sections need new approved query templates (deferred).
- **Single-turn analyst.** It holds no conversation memory (by design in this phase).
- **No authentication.** It is a local, single-user demo bound to localhost.
- **Shared cache.** Cached results and the data window expire after 15 minutes . Restart the app to see a new `mgip transform` immediately.
- **Plain-English mode unvalidated.** It needs an API key and has not been exercised with a live
  model; that is the later evaluation phase.

---

## 10. Configuration, logging, errors, testing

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

## 11. Key architectural decisions

| Decision | Chosen | Alternatives considered | Why |
|---|---|---|---|
| Layering | `core` + `mart` + `ops` | raw/staging/intermediate/mart | Parquet already is the raw layer; fewer layers are easier to maintain |
| Transform tool | Ordered SQL files + Python runner, one transaction | dbt, Airflow | No extra tooling at this scale; the SQL files are modular, so dbt remains an option |
| DB driver | psycopg 3 + SQLAlchemy 2 | psycopg2 | Modern, fast `COPY`, maintained |
| Validation | pandera + explicit relational checks | Great Expectations | Lightweight, code-first, testable |
| Power BI mode | Import | DirectQuery | Small data, full DAX, fast visuals |
| Agent query path | 59 approved templates only, validated, read-only role | LLM-generated SQL | Prompts aren't a security boundary; templates make every query reviewable |
| Agent DB access | Dedicated role, column-level allowlist, AST validator, read-only executor | Prompt-only restrictions | The database and the validator enforce the boundary independently |
| Agent arithmetic | Exact 50-digit `Decimal` in Python | LLM computes; floats | LLMs make arithmetic slips; exact deterministic numbers can be verified |
| LLM integration | Official SDKs behind one `LlmGateway` (Anthropic; optional Gemini) | LangChain `init_chat_model` | Structured outputs, explicit retries and error mapping, no hidden sampling parameters |
| Enums | `TEXT` + `CHECK` | PostgreSQL `ENUM` | Easier to evolve; friendlier for BI and LLMs |
| Analyst context retrieval | Deterministic catalog lookup (17 KPIs, a small allowlist) | Vector store / RAG | The domain is small and closed; deterministic selection is testable and cacheable |
| Analyst audit sink | Append-only JSONL with a question hash | `ops` table | The agent process must not hold `mgip_app` credentials; raw questions are not retained |
| Model outputs | Structured outputs only; no tools, no sampling parameters | Tool calling, free text | Every field is re-validated by code; sampling parameters are rejected by current Claude models |
| Advanced insights | Deterministic rules over verified evidence, business-materiality thresholds | LLM-discovered insights, significance tests | Reproducible and verifiable; the data are not independent draws, so p-values would overstate certainty |
| Containers | Docker for PostgreSQL only | Full containerized stack | Power BI Desktop runs on the Windows host anyway; Python stays native for easy debugging |

---

## 12. Development history

MGIP was built in reviewed stages: architecture and KPI catalog; data generation; validation and
loading; the mart and KPI views; customer analytics, the return lifecycle and seller-risk ML; the
Power BI project; the AI analyst (security, semantic layer, analysis and verification, LLM
gateway and workflow, Streamlit app, hardening, evaluation framework); and the advanced
business-intelligence capabilities with their evaluation. The stage history is in Git; this
documentation describes the resulting system.

## Appendix: former document paths

Source comments and configuration written during development cite documents that were later
consolidated. Some of those files cannot be edited (applied migrations, hash-recorded configuration),
so this table maps every former path to its current location.

| Former path | Now in |
|---|---|
| `docs/DATA_GENERATION.md`, `DATA_LOADING.md`, `DATA_MART.md`, `RETURN_LIFECYCLE.md`, `MIGRATIONS.md` | [DATA_PLATFORM.md](DATA_PLATFORM.md) (generation, loading, mart, return lifecycle, migrations) |
| `docs/AGENT_ANALYSIS.md`, `AGENT_ORCHESTRATION.md`, `LLM_PROVIDERS.md` | [AI_ANALYST.md](AI_ANALYST.md) |
| `docs/PHASE_7_ARCHITECTURE.md` (Phase 7A design; §8 error taxonomy) | [AI_ANALYST.md](AI_ANALYST.md#outcomes-and-error-codes); decisions in §11 above |
| `docs/PHASE_9_DESIGN.md` (§6.3 rule catalogue, §7 diagnosis method, §12 deferred templates) | [AI_ANALYST.md](AI_ANALYST.md) (business insights, KPI change diagnosis, design rationale and deferred work) |
| `docs/PHASE_9B_INSIGHT_ENGINE.md`, `PHASE_9C_ROOT_CAUSE.md`, `PHASE_9D_FOLLOW_UPS.md`, `PHASE_9E_BUSINESS_SUMMARY.md` | [AI_ANALYST.md](AI_ANALYST.md) (capabilities); calibration, examples and performance in [EVALUATION.md](EVALUATION.md) |
| `docs/AGENT_EVALUATION.md`, `PHASE_9F_EVALUATION.md` (§7a: P9-G03), `FINAL_VALIDATION_REPORT.md` | [EVALUATION.md](EVALUATION.md) |
| `docs/STREAMLIT_APP.md` | §9 above |
| `docs/FINAL_PROJECT_HANDOVER.md` | [OPERATIONS.md](OPERATIONS.md), [DEMO.md](DEMO.md), the root README |

