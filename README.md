# Marketplace Growth & Intelligence Platform (MGIP)

**An end-to-end analytics platform for a multi-seller marketplace, with an AI analyst that can only
state numbers it computed and verified.**

MGIP takes a marketplace from raw data to decisions:
- a seeded data generator;
- a secured PostgreSQL warehouse with 17 governed KPIs;
- customer analytics and a seller-risk model;
- a Power BI report and a Streamlit app;
- an AI Business Analyst whose answers are built from approved queries, exact arithmetic and a claim verifier.

> **Synthetic data.** All marketplace data in MGIP is generated (seeded and reproducible) for a
> portfolio project. It describes no real marketplace, customer or seller. Every number, model score
> and insight describes that generated data, not real-world performance.

| Executive Overview (Streamlit) | AI analyst: verified answer with evidence, definitions, caveats and verification |
|---|---|
| ![Executive Overview](docs/screenshots/overview.png) | ![AI analyst answer](docs/screenshots/analyst-answer.png) |

Real captures of the running Streamlit app (headless Edge, FULL synthetic dataset). Others in
[docs/screenshots/](docs/screenshots/): the analyst question form, KPI Explorer, Customer Intelligence,
Seller Performance & Risk and Operations & Fulfilment. There is no Power BI or Business Performance
Summary screenshot: the report has not been opened in Power BI Desktop, and the summary page postdates
the captures.

## Problem

A marketplace team needs numbers it can trust:
- how much demand becomes kept sales and platform revenue;
- which customers return;
- which sellers put the delivery promise at risk;
- how delivery and returns behave.

Common failures, and MGIP's answer to each:

| Failure | MGIP's answer |
|---|---|
| KPIs defined differently in every tool | Each KPI defined once and reconciled with a Python reference and Power BI |
| Ratios averaged instead of pooled; multi-seller orders double-counted | Pooled numerators and denominators; order-level KPIs never split by seller |
| NULLs shown as zero | Missing, censored and suppressed values are labelled, never zero-filled |
| AI assistants that invent numbers | The model words answers; code computes and verifies every number |

## Key features

- **Reproducible data pipeline:**
  - a seeded generator with Parquet output, a manifest and a dataset fingerprint;
  - pandera and business-rule validation;
  - transactional COPY loading;
  - a one-transaction mart rebuild with 9 core and 27 mart quality assertions.
- **17 KPIs:** defined in one catalog, reconciled exactly with an independent Python reference and with Power BI (17/17).
- **Customer analytics:** point-in-time RFM, segments, churn states and forward labels, cohort retention, 12-month value.
- **Seller-risk ML:** chronological purged splits, baselines, calibration, a hash-verified model registry.
- **Power BI:** a report generated from code (PBIP) that reads only the mart through a read-only role.
- **Streamlit app:** KPI pages, a KPI explorer, the AI analyst, and an optional business performance summary.
- **AI Business Analyst:**
  - 59 approved query templates behind a SQL validator and a read-only database role;
  - exact-decimal analysis and an evidence verifier;
  - Anthropic or Gemini behind one gateway;
  - guided questions that work fully offline.
- **Advanced business intelligence** (off by default): rule-based business insights, KPI change diagnosis (where a KPI changed, never why), validated follow-up questions, and a six-section business performance summary.
- **Evaluation:** offline harnesses with deterministic ground truth. The advanced-intelligence suite is checked against an independent oracle.

## Architecture

```text
generate (seeded) ─► validate ─► load (mgip_app, COPY, one transaction)
                                   ─► transform (mart, KPI views, assertions, agent grants; one transaction)
                                        ├─► Power BI            (mgip_bi, read-only, mart only)
                                        ├─► customer analytics · seller-risk ML (registry in mart)
                                        └─► AI analyst          (mgip_agent, allowlisted columns, read-only)
                                               └─► Streamlit app (127.0.0.1)
```

The detailed component map is [docs/ARCHITECTURE.md §2a](docs/ARCHITECTURE.md).

## Technology stack

| Area | Tools |
|---|---|
| Language | Python 3.11+ (tested on 3.12) |
| Database | PostgreSQL 16 (Docker, `postgres:16-alpine`), SQLAlchemy 2, psycopg 3 |
| Data and ML | NumPy, pandas, PyArrow, pandera, scikit-learn |
| AI analyst | LangGraph, sqlglot, official Anthropic SDK; Google GenAI SDK (optional) |
| Apps and BI | Streamlit, Altair, Power BI Desktop (PBIP) |
| Quality | pytest, ruff, mypy (strict), pre-commit |

## Database and the 17 KPIs

| Schema | Contents |
|---|---|
| `core` | 3NF operational tables (customers, sellers, products, sessions, orders, items, payments, shipments, returns, reviews) with PK, FK and CHECK constraints |
| `mart` | Star schema, daily, seller-monthly and cohort aggregates, customer and seller-risk objects, ML registry, `v_kpi_*` views, `bi_*` views, agent views |
| `ops` | Pipeline runs, loads, validation results, schema migrations, agent grants |

| Role | Access |
|---|---|
| `mgip_app` | Owns the schemas; runs the pipeline |
| `mgip_bi` | Read-only on `mart` (Power BI) |
| `mgip_agent` | Read-only sessions, statement timeout, a column-level allowlist of `mart`; no `core` or `ops` |

KPIs, defined in [config/kpi_definitions.yaml](config/kpi_definitions.yaml) (formula, numerator,
denominator, grain, period date, NULL handling):

| Area | KPIs |
|---|---|
| Value | GMV · NMV · Platform Net Revenue · Take Rate · Orders · AOV |
| Funnel | Session Conversion Rate · Cart Abandonment Rate |
| Customers | 90-Day Repeat Purchase Rate · Cohort Retention (Month N) · 12-Month Customer NMV |
| Profitability | Seller Gross Margin Rate |
| Operations | Cancellation Rate · Item Return Rate · On-Time Delivery Rate · Avg Delivery Days · Seller Defect Rate |

## AI Business Analyst and security

```text
question → LLM: structured intent (no SQL, no numbers)
         → code: resolve against the catalog → clarify | refuse | plan of approved templates
         → validated, read-only SQL as mgip_agent (allowlist, timeout, row and byte caps)
         → exact-decimal analysis → evidence
         → LLM: wording with {{evidence}} placeholders → verifier
           (rejects invented numbers, dates, comparisons, causal claims, missing caveats)
         → verified answer, or the deterministic answer, or a labelled refusal / no-data / error
```

**Security boundaries, each enforced independently:**
- **Database:** the agent role can read only allowlisted columns and cannot write.
- **Validator:** a sqlglot validator rejects writes, multiple statements, system catalogs and unlisted objects, columns or functions.
- **Templates:** only the 59 reviewed templates run.
- **Model:** it has no SQL field and never sees result values while wording.
- **Refusals:** they never repeat untrusted input.
- **Audit log:** it stores a hash of the question, never its text.

Full description: [docs/AI_ANALYST.md](docs/AI_ANALYST.md); security reference: [docs/AGENT_SQL_SECURITY.md](docs/AGENT_SQL_SECURITY.md).

**Advanced business intelligence** (`ANALYST_INSIGHTS=true`; no language model):
- 7 insight rules with versioned materiality thresholds;
- contribution analysis that shows where a KPI changed, never why;
- up to 3 validated follow-up questions;
- a Business Performance Summary across revenue, customers, sellers, funnel, operations, and delivery and returns.

## Customer analytics and seller-risk ML

- **Customer analytics:**
  - point-in-time RFM scores, segments, observed churn states and forward labels;
  - cohort retention, 90-day repeat rate, 12-month value;
  - exact SQL to Python parity and leakage tests. No churn model is trained.
- **Seller risk:**
  - an approved rule-based tier (observed);
  - separately, an ML probability that a low or medium seller becomes high risk within the next three monthly snapshots (about 90 days).
  - Logistic regression was selected over random forest and baselines:

    | Model (synthetic test set) | PR-AUC |
    |---|---|
    | Logistic regression (selected) | **0.702** |
    | Rule policy | 0.320 |
    | Base rate | 0.223 |

    Calibrated ECE is 0.035. The scores describe the synthetic data only.

Details: [CUSTOMER_ANALYTICS](docs/CUSTOMER_ANALYTICS.md), [SELLER_RISK_ML](docs/SELLER_RISK_ML.md); the data pipeline, schemas and KPIs: [DATA_PLATFORM](docs/DATA_PLATFORM.md).

## Power BI and Streamlit

**Power BI** (`powerbi/MGIP.pbip`, generated by `powerbi/build/build_pbip.py`):
- **Model:** 24 tables, 15 single-direction relationships, 92 explicit measures.
- **Main pages:** Executive Overview, Funnel & Traffic, Customer Intelligence, Seller Performance & Risk, Product & Pricing, Operations & Fulfillment.
- **Extra pages:** a KPI Check page, and seller and customer drill-through pages.
- **Reconciliation:** `python powerbi\build\reconcile.py` checks every KPI measure against the SQL views: [17/17 match](docs/POWERBI_RECONCILIATION.md).
- **Not yet done:** opening and refreshing the report in Power BI Desktop ([POWERBI.md](docs/POWERBI.md)).

**Streamlit** (`mgip app`, http://127.0.0.1:8501). Pages:
- Executive Overview;
- AI Business Analyst;
- KPI Explorer;
- Customer Intelligence;
- Seller Performance & Risk;
- Operations & Fulfilment;
- Business Performance Summary (only with `ANALYST_INSIGHTS=true`).

Panels that would need an unapproved query template say "not available yet" ([ARCHITECTURE §9](docs/ARCHITECTURE.md#9-streamlit-application)).

## Evaluation and testing

All offline: no language model is called and no API key is configured.

| Suite | Result |
|---|---|
| Analyst evaluation (123 cases) | Deterministic ground truth; gold, scripted and fault-injection modes; real-SDK rehearsals against a mock transport for Anthropic and Gemini |
| Advanced-intelligence evaluation (130 cases, independent oracle) | **130/130**. Insight detection: 24 true positives, 0 false positives, 0 false negatives. 187/187 contribution values. All 6 deliberate threshold mutations detected |
| Original 123 cases, advanced intelligence off vs on | Identical outcomes, evidence and template calls |
| Test suites at project closure | 1,119 unit · 237 integration (+1 expected skip) · 70 FULL-dataset, all passing |

Methodology, per-category results, security tests and reproduction commands: [docs/EVALUATION.md](docs/EVALUATION.md).

**Not evaluated:** a real model's interpretation and wording quality. The live stages are locked and budgeted.

## Installation and setup

Prerequisites: Python 3.11+, Docker Desktop, Git. Power BI Desktop is optional. Commands are for
Windows PowerShell.

```powershell
git clone <repository-url> mgip; cd mgip
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -e ".[dev]"

Copy-Item .env.example .env      # set the four database passwords; leave the API keys empty
docker compose up -d             # PostgreSQL 16 on 127.0.0.1:5433 (POSTGRES_PORT), roles and schemas
docker compose ps                # wait for "healthy"

mgip init-db                                                 # core + ops DDL (idempotent)
mgip generate --profile full --seed 42 --run-id full_s42     # --profile dev: about 10x smaller
mgip validate --run-id full_s42
mgip load --run-id full_s42
mgip transform                   # mart, KPI views, assertions, agent grants (one transaction)
mgip quality
mgip healthcheck
mgip ml train                    # optional: seller-risk models
```

Environment variables and provider configuration: [.env.example](.env.example) (placeholders only)
and [OPERATIONS.md](docs/OPERATIONS.md#1a-environment-variables) (provider set-up, timings,
troubleshooting).

## Running

```powershell
mgip app                                 # Streamlit on http://127.0.0.1:8501
python scripts\demo_offline.py           # offline AI demo: answer, clarification, refusal, explain-change

ruff check . ; ruff format --check . ; mypy src
pytest                                   # unit (no database, no LLM)
pytest -m integration                    # test database (small generated runs, end-to-end platform test)
pytest -m dataset                        # the loaded FULL database
python -m mgip.eval offline --mode gold  # analyst evaluation harness (123 cases)
python -m mgip.eval phase9               # advanced-intelligence evaluation (130 cases) + 123-case regression
```

To try the Business Performance Summary, set `ANALYST_INSIGHTS=true` in `.env` and restart `mgip app`.

## Demo walkthrough (about 5–7 minutes)

1. **Executive Overview:** 2025 vs 2024 KPI cards; rates change in percentage points.
2. **KPI Explorer:** AOV's "Not supported (and why)": order-level KPIs are never split by seller.
3. **AI analyst, guided question:** "where did on-time delivery change, by carrier, 2025 vs 2024?" Open Evidence and Verification.
4. **`python scripts\demo_offline.py`:** a clarification ("revenue") and a refusal (seller AOV), neither reaching the database.
5. **`python powerbi\build\reconcile.py`:** 17/17 match.
6. **Evaluation summary and limitations.**

The full script with expected values is in [docs/DEMO.md](docs/DEMO.md).

## Known limitations

- **Synthetic data:** results are not benchmarks or forecasts.
- **No live-LLM evaluation:** plain-English interpretation and narration quality are unmeasured.
- **Power BI:** generated, schema-validated and reconciled, but not opened or refreshed in Power BI Desktop.
- **Local demo:** single user, localhost only, no authentication. It is **not production-ready**; see the [deployment prerequisites](docs/OPERATIONS.md#6-deployment-prerequisites).
- **Insights** are business-materiality screens, not statistical significance tests.

## Future improvements (deferred, not implemented)

- **New query templates, each needing review and approval:** customer segments and churn states, new-customer counts, seller risk-tier distribution and ML probabilities in the analyst, return reasons, active-seller count, seller handling time.
- **A live, budgeted evaluation** of a real model (the locked live stages).
- **Before any shared deployment:** authentication, TLS, managed secrets and password rotation, dependency scanning, a tamper-proof audit sink, backups and monitoring.
- **Performance:** materialising the session-dimension view used by four templates (proposed in [OPERATIONS.md](docs/OPERATIONS.md)).

## Documentation

| Document | Contents |
|---|---|
| [ARCHITECTURE](docs/ARCHITECTURE.md) | System design, component map, Streamlit application, design decisions |
| [DATA_PLATFORM](docs/DATA_PLATFORM.md) | Data generation, validation and loading, schemas, mart, the 17 KPIs, return lifecycle, migrations, quality checks |
| [AI_ANALYST](docs/AI_ANALYST.md) | The AI analyst end to end, advanced business intelligence, provider abstraction |
| [AGENT_SQL_SECURITY](docs/AGENT_SQL_SECURITY.md) | Database role, allowlist, SQL validator, executor, prompt-injection and refusal handling |
| [AGENT_SEMANTIC_LAYER](docs/AGENT_SEMANTIC_LAYER.md) | Generated catalog: KPIs, aliases, 59 approved templates, refusal reasons |
| [CUSTOMER_ANALYTICS](docs/CUSTOMER_ANALYTICS.md) · [SELLER_RISK_ML](docs/SELLER_RISK_ML.md) | Customer analytics; seller-risk rules and model |
| [POWERBI](docs/POWERBI.md) · [POWERBI_MODEL](docs/POWERBI_MODEL.md) · [POWERBI_RECONCILIATION](docs/POWERBI_RECONCILIATION.md) | Power BI report, generated model reference, generated reconciliation |
| [EVALUATION](docs/EVALUATION.md) | Evaluation methodology and results, security tests, regression, release validation |
| [OPERATIONS](docs/OPERATIONS.md) · [DEMO](docs/DEMO.md) | Runbook, environment, security checklist, deployment prerequisites; demonstration plan |

## Author

Developed by Anup Kumar with assistance from Claude Code, an AI coding assistant.
