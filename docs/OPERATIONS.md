# MGIP operations runbook

> All data is synthetic. This runbook covers a **local, single-user** setup. It is not a deployment
> guide; see "Deployment prerequisites" at the end.

## 1. Fresh setup (Windows PowerShell)

Prerequisites: Python 3.11 or newer (3.12.1 tested), Docker Desktop (running), Git. Power BI Desktop
is optional.

```powershell
git clone <repository-url> mgip; cd mgip
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -e ".[dev]"                     # measured: about 10 minutes on a clean venv (downloads)
pip check                                   # expect: No broken requirements found.

Copy-Item .env.example .env
notepad .env                                # set POSTGRES_SUPERUSER_PASSWORD, MGIP_APP_PASSWORD,
                                            # MGIP_BI_PASSWORD, MGIP_AGENT_PASSWORD (long, unique)
docker compose up -d                        # PostgreSQL 16 on 127.0.0.1:5433; roles, schemas, test DB
docker compose ps                           # wait until "healthy"

mgip init-db
mgip generate --profile full --seed 42 --run-id full_s42
mgip validate --run-id full_s42
mgip load --run-id full_s42
mgip transform
mgip quality
mgip healthcheck
mgip app                                    # http://127.0.0.1:8501
```

Optional:
- `mgip ml train` then `mgip ml predict --model-version <v>`: seller-risk models.
- `mgip analyze customers`: customer report.
- `python powerbi\build\build_pbip.py`: regenerate the Power BI project.

### Manual steps that cannot be automated safely

| Step | Why manual |
|---|---|
| Choosing and storing the four database passwords in `.env` | Secrets must be created and kept by a person; they are never generated into or committed to the repo |
| Installing and starting Docker Desktop | System software and licensing |
| Power BI Desktop: open `powerbi\MGIP.pbip`, enter `mgip_bi` credentials (Database authentication, `localhost:5433`, database `marketplace`), refresh | Credentials live in Power BI's own credential store; the GUI cannot be driven here |
| Setting `ANTHROPIC_API_KEY` or `GEMINI_API_KEY` (with `LLM_PROVIDER` and `LLM_MODEL`) | Only when live use is approved (cost); without it, guided questions still work. See [AI_ANALYST.md](AI_ANALYST.md#provider-abstraction) |
| Approving new query templates | Governance decision (see the "not available yet" panels) |
| `docker compose down -v` (deletes the database volume) | Destructive; only on purpose |

## 1a. Environment variables

`.env` is git-ignored and holds the secrets; `.env.example` (tracked) holds placeholders only and
documents every key. Values are read through `pydantic-settings` as `SecretStr` and are never logged.

| Variable | Purpose |
|---|---|
| `POSTGRES_PORT` (5433), `POSTGRES_DB` (`marketplace`), `POSTGRES_TEST_DB` (`marketplace_test`) | Database location; the test database is used by `pytest -m integration` |
| `POSTGRES_SUPERUSER_PASSWORD`, `MGIP_APP_PASSWORD`, `MGIP_BI_PASSWORD`, `MGIP_AGENT_PASSWORD` | Role passwords (secrets): Docker bootstrap superuser, pipeline owner, Power BI reader, AI-analyst reader |
| `LLM_PROVIDER` (`anthropic` \| `gemini`), `LLM_MODEL` | Provider and pinned model id; a model of the other provider is refused. `openai` and `ollama` are reserved and fail closed |
| `ANTHROPIC_API_KEY`, `GEMINI_API_KEY`, `GEMINI_THINKING` | Empty by default. Only plain-English questions and an approved live evaluation need a key; guided questions work without one |
| `ANALYST_INSIGHTS` | Advanced business intelligence (insights, follow-up questions, the Business Performance Summary page). Default **false** |
| `AGENT_STATEMENT_TIMEOUT_MS`, `AGENT_MAX_ROWS`, `AGENT_MAX_RESULT_BYTES` | AI-analyst query limits |

Provider set-up (Claude or Gemini, `pip install -e ".[gemini]"` for Gemini):
[AI_ANALYST.md](AI_ANALYST.md#provider-abstraction).

**Advanced business intelligence.** Set `ANALYST_INSIGHTS=true` in `.env` and restart `mgip app`.
The AI Business Analyst then shows suggested next questions under an answer, and the **Business
Performance Summary** page appears in the "AI" group. Set it back to `false` to restore the default
behaviour exactly.

## 2. Everyday commands

| Task | Command |
|---|---|
| Start or stop the database | `docker compose up -d` / `docker compose stop` |
| Health | `mgip healthcheck` |
| Rebuild the mart after a new load | `mgip transform` (the app's cache expires after 15 minutes, or restart `mgip app`) |
| All assertions | `mgip quality` |
| App | `mgip app` (port: `mgip app --port 8502`; equivalent: `streamlit run src/mgip/app/main.py`). Binds to 127.0.0.1 (`.streamlit/config.toml`) |
| Customer report / seller-risk models | `mgip analyze customers`; `mgip ml train`, `mgip ml predict --model-version <v>` |
| Power BI project and reconciliation | `python powerbi\build\build_pbip.py`; `python powerbi\build\reconcile.py` |
| Evaluation (offline) | `python -m mgip.eval offline --mode gold`; `python -m mgip.eval phase9` ([EVALUATION.md](EVALUATION.md#how-to-reproduce)) |
| Schema migrations and rollback | Applied automatically by `mgip init-db`, `load`, `transform`, `quality` and `validate`; manual rollback scripts and recovery steps: [DATA_PLATFORM.md](DATA_PLATFORM.md#database-migrations) |
| Offline AI demo | `python scripts\demo_offline.py` |
| Tests | `pytest`; `pytest -m integration`; `pytest -m dataset` |
| Lint and types | `ruff check .; ruff format --check .; mypy src` |

## 3. Troubleshooting

| Symptom | Cause | Fix |
|---|---|---|
| App: "The analytics backend is unavailable" | PostgreSQL down, wrong `.env`, mart not built | `docker compose up -d`; `mgip healthcheck`; `mgip transform` |
| `mgip load`: "No validation report for run" | Load requires a passed validation | `mgip validate --run-id <id>` first |
| Port 5433 in use | Another service | Change `POSTGRES_PORT` in `.env` **and** the Power BI `PgServer` parameter |
| Power BI cannot connect | Wrong port or credentials | `localhost:5433`, user `mgip_bi`, password from `.env` |
| Analyst "Ask in plain English" disabled | No key for the configured `LLM_PROVIDER` (the page names the variable) | Expected; use the guided tab |
| Transform fails | An assertion or the grant check failed | The whole transform rolled back; the previous mart is intact. Read the failing assertion name in the output |

## 4. Logs and audit

| What | Where | Notes |
|---|---|---|
| Pipeline runs and loads | `ops.pipeline_runs`, `ops.data_loads` | Written by `mgip_app` |
| AI analyst audit | `logs/agent_audit.jsonl` (git-ignored) | One JSON line per question: outcome, intent, templates, evidence ids, verification, fallback reason, LLM usage, timings. **No question text** (SHA-256 and length only); credentials scrubbed. Rotated at 10 MB with 5 backups |
| App errors | Server console | The browser never shows tracebacks (`client.showErrorDetails = "none"`) |

## 4a. Measured performance (this machine, Windows 11, Python 3.12.1, PostgreSQL 16 in Docker)

Measured on 2026-11-24. FULL profile: about 100k orders and 2.4M sessions. Numbers vary by machine;
they are measurements, not guarantees.

| Operation | Wall time | Peak memory | How measured |
|---|---|---|---|
| `pip install -e ".[dev]"` (clean venv, downloads) | 620 s | n/a | fresh venv |
| Fresh PostgreSQL container to healthy | 8–10 s | n/a | throwaway container |
| `mgip init-db` | 15 s | n/a | fresh database |
| `mgip generate --profile full` | 34–48 s | 670 MB | in-process peak working set |
| `mgip validate` | 35–36 s | 1,033 MB | in-process peak working set |
| `mgip load` (FULL) | 113–124 s | 498 MB | in-process peak working set |
| `mgip transform` (FULL; 27 assertions) | 104–138 s | 75 MB (work runs in PostgreSQL) | in-process peak working set |
| `mgip quality` | 29–39 s | 64 MB | in-process peak working set |
| 59 approved templates as `mgip_agent` | median 0.20–0.24 s, p90 0.55 s, max 2.0 s (session-dimension templates, which re-aggregate 2.4M sessions in a view) | n/a | all 59, cold and repeated |
| Validator policy discovery (once per app start) | 0.17–0.23 s | n/a | after the loopback fix below |
| AI analyst, guided (fake gateway), end to end | 0.08–1.5 s per question | n/a | 7 intents |
| Streamlit page render (AppTest, includes about 2.5 s harness overhead) | first 2.6–7.5 s (overview 17 s cold process start); cached 2.7–5.1 s | 273 MB process peak | each page twice |

**Problems found by measurement and fixed:**
- **Slow connections.** Binding PostgreSQL to `127.0.0.1` only made every new connection to
  `localhost` wait for an IPv6 timeout: 10 s, and up to 130 s without a connect timeout. Publishing
  on both loopback addresses (`127.0.0.1` and `[::1]`) brought a connection back to 0.06 s, and app
  startup policy discovery from 10.4 s to 0.2 s.
- **Unneeded SDK import.** Without an API key, the analyst page still imported the Anthropic SDK
  (6.3 s) just to report "not configured". The gateway now checks credentials first, so the page's
  first render dropped from 20 s to 2.6 s.

**Not changed (proposed, needs approval):**
- Materialising `agent_sessions_monthly` as a table in the transform would cut the four
  session-dimension templates from about 1.4 s to milliseconds. It is a query-template SQL change, so it is left
  for review.

## 5. Security checklist (verified 2026-11-24; re-checked at project closure)

| Control | Status |
|---|---|
| Roles | `mgip_app` (owner), `mgip_bi` (read-only `mart`), `mgip_agent` (read-only, column-level allowlist, timeout); no role memberships or PUBLIC grants (assertion 26) |
| Agent SQL | Only the 59 approved templates; sqlglot validator (R01–R22); read-only transaction; row and byte caps; error mapping without driver text |
| LLM boundary | Structured outputs only; no SQL, table or column fields; the question and database labels are delimited data; the narrator sees no values |
| Evidence | Every number is a verified placeholder; deterministic fallback; mandatory caveats and disclaimer |
| Network | PostgreSQL published on loopback only (**127.0.0.1** and **[::1]**); Streamlit bound to **127.0.0.1**; usage statistics off |
| Secrets | Only in `.env` (git-ignored; `SecretStr`); `.env.example` has placeholders; no credentials in Power BI files or the repo history |
| Customer data | The agent and app read no customer-level table or identifier |
| UI | No SQL input; HTML only from static or escaped strings; database text shown as plain text |
| Refusals | An unknown KPI-field value is refused without being repeated; the audit keeps only its length and a hash prefix |
| Optional features | `ANALYST_INSIGHTS` is off by default; when off, the analyst graph, responses and audit records are unchanged |

**Before any deployment, rotate** all four database passwords in `.env`: `POSTGRES_SUPERUSER_PASSWORD`,
`MGIP_APP_PASSWORD`, `MGIP_BI_PASSWORD` and `MGIP_AGENT_PASSWORD`. They were used throughout development
on this machine. No API key exists yet.

## 6. Deployment prerequisites

The platform is a local demo. Before exposing it to anyone else, it needs:
- authentication and authorisation for the app;
- TLS for PostgreSQL and the app (with a reverse proxy);
- rotated, managed secrets (a vault rather than `.env`);
- a dependency vulnerability scan (for example `pip-audit` in CI);
- an audit sink that cannot be edited locally;
- backups of the database volume;
- an approved live-LLM evaluation and budget before enabling plain-English questions for users;
- rate limiting and abuse protection for the analyst;
- a review of `ANALYST_INSIGHTS` before enabling it for users;
- monitoring and alerting.

None of these is done. The platform is **not production-ready**.
