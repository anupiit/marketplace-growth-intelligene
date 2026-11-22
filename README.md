# Marketplace Growth & Intelligence Platform

End-to-end analytics over a multi-seller e-commerce marketplace: a PostgreSQL analytical database,
KPI and cohort analytics in Python, Power BI dashboards, and a LangGraph **AI Business Analyst** that
answers natural-language questions with validated, read-only SQL and evidence-backed recommendations.

> **Data disclaimer.** The dataset is synthetic and reproducible (seeded). The patterns it contains
> come from documented generator assumptions in [config/data_generation.yaml](config/data_generation.yaml).
> Any findings describe that synthetic data, not a real business. Correlations found in it, and the
> performance of models trained on it (PR-AUC, ROC-AUC, precision@k, …), **do not demonstrate
> real-world predictive performance**. They show how recoverable the generator's own assumptions are.
> Recommendations are hypotheses to test, not expected business improvements. See
> [ARCHITECTURE §6.3](docs/ARCHITECTURE.md#63-synthetic-data-limitations).

**Status:** Phase 5C, leakage-free seller-risk machine learning, is complete (see [docs/SELLER_RISK_ML.md](docs/SELLER_RISK_ML.md)). Phase 5B: [docs/RETURN_LIFECYCLE.md](docs/RETURN_LIFECYCLE.md), [docs/MIGRATIONS.md](docs/MIGRATIONS.md). Phase 5A: [docs/CUSTOMER_ANALYTICS.md](docs/CUSTOMER_ANALYTICS.md). Earlier phases: see [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md),
[docs/DATA_GENERATION.md](docs/DATA_GENERATION.md), [docs/DATA_LOADING.md](docs/DATA_LOADING.md) and
[docs/DATA_MART.md](docs/DATA_MART.md).

## Data model at a glance

Core entities: customers, sellers, categories, products, sessions, orders, order items, payments,
shipments, returns and **reviews** (verified reviews link to the purchased order line). The `mart`
schema exposes a star schema for Power BI and the AI agent.

## KPIs

17 KPIs are defined in [config/kpi_definitions.yaml](config/kpi_definitions.yaml), each with its
business meaning, numerator, denominator, grain, NULL handling and edge cases. All 17 are implemented as
`mart.v_kpi_*` views (plus `mart.v_kpi_summary`) and reconcile exactly with an independent Python reference:

| Area | KPIs |
|---|---|
| Value | GMV · NMV · Platform Net Revenue · Take Rate · Orders · AOV |
| Funnel | Session Conversion Rate · Cart Abandonment Rate |
| Customers | 90-Day Repeat Purchase Rate · Cohort Retention (Month N) · 12-Month Customer NMV |
| Profitability | Seller Gross Margin Rate |
| Operations | Cancellation Rate · Item Return Rate · On-Time Delivery Rate (SLA) · Avg Delivery Days · Seller Defect Rate |

Session-to-order **conversion attribution** follows a single documented rule set (checkout session,
30-minute window, bots excluded, anonymous sessions included). It is implemented as a tested
reference in `mgip.analytics.attribution`.

**Seller risk** has two separate outputs: a transparent **rule-based tier**
([config/seller_risk_rules.yaml](config/seller_risk_rules.yaml)), implemented point-in-time in
`mart.seller_risk_rule_tiers`, and an **ML probability** of becoming high-risk in the next 90 days
(Phase 5), evaluated with time-based splits against baselines. Seller defects are charged only on
evidence: out-of-stock cancellations on multi-seller orders stay unattributed, and the handling clock
starts once an order is paid (see [docs/DATA_MART.md](docs/DATA_MART.md)). Historical snapshots judge
seller-fault returns on the **dated return lifecycle**: a request rejected after the snapshot still
counts at it. Legacy rows without lifecycle dates keep unknown dates as unknown (see
[docs/RETURN_LIFECYCLE.md](docs/RETURN_LIFECYCLE.md)).

## Stack

Python 3.11+ · PostgreSQL 16 (Docker) · SQLAlchemy 2 / psycopg 3 · pandas / NumPy · pandera ·
scikit-learn · matplotlib / seaborn · Power BI · LangGraph / LangChain · sqlglot · Streamlit

## Quick start (Windows PowerShell)

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -e ".[dev,anthropic]"      # or [dev,openai] / [dev,ollama]

Copy-Item .env.example .env            # then edit the passwords (and API key, later)

docker compose up -d                   # PostgreSQL + roles + schemas
docker compose ps                      # wait for "healthy"

pytest                                 # unit tests
python -m mgip.healthcheck             # verifies DB roles, schemas, read-only enforcement

mgip generate --profile dev --seed 42   # ~10k orders  -> data/raw/<run_id>/ (Parquet + manifest)
mgip generate --profile full --seed 42  # ~100k orders, ~2.4M sessions, about 19 s

mgip validate --run-id <run_id>         # checksums, schemas, 272 checks -> data/processed/<run_id>/
mgip load --run-id <run_id>             # one transaction: TRUNCATE + COPY + assertions (needs a passing validation)
mgip transform                          # rebuild mart (star schema, aggregates, KPI views) in one transaction (~85 s FULL)
mgip quality                            # 33 core + mart SQL assertions, exit 1 on failure
mgip analyze customers                  # SYNTHETIC customer report: segments, retention, churn, value
mgip ml train                           # SYNTHETIC seller-risk models: chronological split, baselines, registry
mgip ml predict --model-version <v>     # score the latest snapshot with a hash-verified model
pytest -m integration                   # integration tests against POSTGRES_TEST_DB
pytest -m dataset                       # main-DB mart vs independent Python KPI reference
```

macOS/Linux: use `source .venv/bin/activate` and `cp .env.example .env`.

## Repository layout

| Path | Purpose |
|---|---|
| `src/mgip/` | Python package (config, db, generation, validation, pipeline, analytics, ml, viz, agent) |
| `sql/` | DDL, mart builds, KPI views, data-quality assertions |
| `config/` | Generator assumptions, KPI catalog with attribution rules, seller risk rules |
| `docker/` | PostgreSQL bootstrap (roles, schemas, grants) |
| `powerbi/` | Dashboards and the DAX measure catalog |
| `app/` | Streamlit UI for the AI analyst |
| `tests/` | Unit tests and integration tests (`pytest -m integration`) |
| `docs/` | Architecture and design decisions |

## Security notes

- Secrets live only in `.env` (git-ignored). The app never logs them.
- Power BI and the AI agent connect with **separate read-only roles** limited to the `mart` schema.
- Agent SQL goes through AST validation, a schema allowlist, row limits, a statement timeout, and an
  audit log before and after execution.
