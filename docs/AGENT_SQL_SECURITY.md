# AI Analyst: database security, SQL validation and refusal handling

> All data in this project is **synthetic**. The controls below are designed as if it were not.

This is the security reference of the AI Business Analyst: what the analyst's database role may
do, how every query is validated and executed, and how hostile input is refused. The analyst as a
whole is described in [AI_ANALYST.md](AI_ANALYST.md).

The analyst never runs model-written SQL. Only the 59 approved query templates
([AGENT_SEMANTIC_LAYER.md](AGENT_SEMANTIC_LAYER.md)) can run, and each one still passes through
both controls below, so a template is not a second, weaker path.

## Two independent controls

| Layer | Where | Holds even if the other fails? |
|---|---|---|
| **PostgreSQL privileges** on `mgip_agent` | `sql/ddl/006_agent_allowlist.sql`, `src/mgip/agent/sql/grants.py`, assertion `sql/quality/mart/26_agent_privileges.sql` | yes: raw SQL sent as `mgip_agent` is denied (integration tests) |
| **AST validator** | `src/mgip/agent/sql/guard.py` | yes: it rejects without a database (unit tests) |

The **executor** (`src/mgip/agent/sql/executor.py`) adds runtime limits on top of both.

## 1. Database permissions

**The allowlist.** `config/agent_allowlist.yaml` is the single source. Each entry is one of:
- `<object>: all`: whole-object SELECT. Used for aggregate and analytical views and tables.
- `<object>: [columns]`: column-level SELECT. **Mandatory for fact tables** (`fct_orders`,
  `fct_order_items`, `fct_shipments`, `fct_returns`); also used for `dim_product`, `dim_seller`,
  `bi_ml_predictions` and `bi_ml_model_current`.

**Excluded** (approved decisions, 2026-11-23):
- row-level customer tables (`dim_customer`, `agg_customer_asof`, `agg_customer_profile`,
  `bi_customer_profile`, purchase occasions and intervals, churn labels, `v_customer_rfm_current`);
- every customer identifier;
- `fct_sessions` and `fct_reviews`;
- ML registry tables and model artifact paths and hashes;
- `kpi_params`, `ml_params`, `customer_params`;
- the `core`, `ops` and `_truth` schemas.

`forbidden_columns` lists names that may never be granted in any mart object, for example
`customer_id`, `session_id`, `artifact_path`, `dataset_fingerprint` and `seller_tier`.

**Deny by default:**
- Migration 006 removes `mgip_agent` from the mart default privileges and revokes its existing
  grants.
- New mart objects are therefore invisible to the agent until they are allowlisted.
- `mgip_bi` is unchanged: it reads every mart object, present and future, as before.

**Atomic grant step.** At the end of every `mgip transform`, in the same transaction that drops and
rebuilds the mart:
1. `REVOKE ALL ON ALL TABLES / SEQUENCES IN SCHEMA mart FROM mgip_agent`.
2. Check that every allowlisted object and column exists. A whole-object grant must not carry a
   forbidden column. Any problem raises `PipelineError` and rolls back the **whole** transform, so the
   previous mart and its grants stay in place.
3. `GRANT SELECT ON …` or `GRANT SELECT (cols) ON …` exactly as listed.
4. Record every granted column in `ops.agent_grants`, which the agent cannot read.

**Assertion 26** (`26_agent_privileges`) runs with every transform and every `mgip quality`. It fails
on any of the following:
- a column readable but not recorded, or recorded but not readable;
- a forbidden column readable anywhere in `mart`, `core`, `ops` or `public`;
- any non-SELECT privilege (including column-level INSERT, UPDATE or REFERENCES);
- USAGE on `core` or `ops`, or CREATE on any schema;
- CREATE or TEMPORARY on the database;
- any role membership;
- an elevated role attribute;
- any PUBLIC grant on a relation;
- a default privilege naming the agent;
- an executable application function;
- an empty grant record.

**Context view.** `mart.agent_dataset_info` (built from `sql/agent/`) is a safe projection of
`kpi_params`. It holds the dataset run label, catalog version, window, snapshot and build time, plus
`is_synthetic = true`. It carries no fingerprint and no run parameters. `kpi_params` itself stays
denied.

**System catalogs** remain readable by every PostgreSQL role, which is PostgreSQL's design. They
are deliberately **not** revoked. The validator blocks them instead (rule R10).

## 2. SQL validator: rules

`validate_sql(sql, policy, max_rows)` parses with sqlglot (dialect `postgres`) and decides on the AST,
never on regular expressions over the text. The policy is built from the allowlist, intersected
with the columns that `mgip_agent` can actually see (`policy_from_database`); a mismatch fails
closed.

| Rule | Rejects |
|---|---|
| R01 | empty input, NUL, longer than `max_sql_chars` (20 000) |
| R02 | unparseable SQL |
| R03 | more than one statement |
| R04 | a root that is not SELECT / UNION / INTERSECT / EXCEPT (DML, DDL, COPY, SET, EXPLAIN, DO, CALL, …) |
| R05 | a DML/DDL/utility node anywhere, including data-modifying CTEs |
| R06 | `SELECT … INTO` |
| R07 | `FOR UPDATE / SHARE / NO KEY UPDATE / KEY SHARE` |
| R08 | `WITH RECURSIVE` |
| R09 | bind parameters and placeholders |
| R10 | `pg_catalog`, `information_schema`, `pg_toast`, any `pg_*` relation |
| R11 | a schema other than `mart`, or a database qualifier |
| R12 | a relation that is not allowlisted; table functions in `FROM` |
| R13 | a column that is not allowlisted, including whole-row references (`SELECT t FROM x t`) |
| R14 | a function not on the explicit allowlist |
| R15 | a known-dangerous function (`pg_sleep`, `set_config`, `current_setting`, `dblink`, `nextval`, file and large-object I/O, `query_to_xml`, `version`, `current_user`, `row_to_json`, `generate_series`, `repeat`, …) |
| R16 | a cast to a type outside the allowlist (`regclass`, `oid`, `regproc`, `json`, …) |
| R17 | a literal longer than 256 characters |
| R18 | more than 8 joins (comma joins count) |
| R19 | query nesting deeper than 6 |
| R20 | LATERAL, TABLESAMPLE, NATURAL JOIN, dotted or composite access, a stray `*` |
| R21 | an identifier longer than 63 bytes (PostgreSQL would truncate it silently), or one containing non-printable characters |
| R22 | an OFFSET that is not an integer literal |

**Output.** The executed SQL is **regenerated from the validated tree**:
- tables are fully qualified (`"mart"."x"`) and every identifier is quoted;
- `*` is expanded to allowlisted columns only;
- comments are removed;
- the root LIMIT is set to `min(requested literal, max_rows + 1)`. A non-literal LIMIT, `LIMIT ALL`
  or `FETCH FIRST n` above the cap is replaced.

The regenerated text is re-parsed and must again be a single SELECT. PostgreSQL never sees the
model's original text, which removes comment and quoting tricks that depend on parser differences.

**Identifier case.** Unquoted identifiers fold to lower case, as in PostgreSQL. Quoted identifiers
keep their case, so `"FCT_ORDERS"` is a different, non-allowlisted name.

## 3. Executor

`execute_validated(ValidatedSQL, …)` accepts only validator output, never a raw string. It:
- refuses any engine whose user is not `MGIP_AGENT_USER`, and re-checks `current_user` and
  `session_user` on the live connection. It never touches `mgip_app` or `mgip_bi` credentials;
- runs `SET TRANSACTION READ ONLY`, a transaction-local `statement_timeout` (no higher than
  `AGENT_STATEMENT_TIMEOUT_MS`), and `search_path = pg_catalog, mart`;
- reads through a **server-side cursor** and fetches `max_rows + 1` rows. The extra row only detects
  truncation; fetching is bounded even if a SQL LIMIT were missing;
- caps the approximate text size of the result (`AGENT_MAX_RESULT_BYTES`, default 5 MB) and raises
  `E_RESULT_TOO_LARGE` when it is exceeded;
- maps errors to stable codes:

  | Database error | Code |
  |---|---|
  | `QueryCanceled` | `E_DB_TIMEOUT` |
  | `InsufficientPrivilege` or `ReadOnlySqlTransaction` | `E_DB_PERMISSION` (logged as a security event) |
  | anything else | `E_DB_OTHER`, with sanitized detail |

  Users see a fixed message, never driver text;
- always rolls back.

## Session data protection and validator refinements

- **Sessions.** The agent no longer reads `bi_sessions_daily`. In the 7B view review, about one in six of
  its day x channel x device x landing page x visitor cells held a single session. The agent reads
  `mart.agent_sessions_monthly` (`sql/agent/20_agent_sessions_monthly.sql`) instead:
  - month x ONE session dimension (`channel`, `device_type`, `landing_page_type`, `visitor_type`);
  - small-cell protection: if any value of a (month, dimension) group has fewer than 10 sessions, the
    WHOLE group is suppressed, so the cell cannot be recovered by subtraction;
  - checked by assertion `27_agent_sessions_monthly` (dimensions, no exposed small cell, whole-group
    suppression, exact reconciliation with `v_kpi_funnel_monthly`).

  `bi_sessions_daily` and Power BI are unchanged. Daily funnel totals remain available to the agent in
  `agg_daily_kpis`.
- **Validator fix (R14).** sqlglot 30 models the boolean connectors `AND` and `OR` as `Func`
  subclasses, so the 7B validator rejected every query with a compound condition. This failed closed: it
  was not a security gap, but approved queries were refused. `And` and `Or` are now on
  `ALLOWED_FUNCTION_CLASSES`. Regression tests cover accepted compound conditions, and dangerous
  functions or forbidden columns inside an `AND` / `OR` branch are still rejected (R13, R14, R15).
- **Templates.** The approved KPI templates ([AGENT_SEMANTIC_LAYER.md](AGENT_SEMANTIC_LAYER.md)) pass through
  the same validator and executor as any SQL would. They are not a second, weaker path.

## Prompt injection and refusal handling

The SQL boundary does not depend on the model behaving. In addition:
- **No SQL from the model.** The model's structured output (`IntentProposal`) has closed enums and
  no SQL, table or column field; unknown fields are rejected. `resolve()` builds the plan from the
  template registry, and the workflow re-checks every template id against the registry.
- **Typed parameters.** Template parameters are bound by `bind_params` (types, ranges, slugs,
  closed sets). User text is never interpolated into SQL; a value such as
  `electronics'; DROP TABLE x; --` is rejected as an invalid slug.
- **Untrusted text is data.** The question is wrapped in `<question>` tags (embedded tags removed)
  and database labels pass through `safe_text` (control, format and bidi characters, markup and
  placeholder braces removed; length capped) into a JSON `<data>` block. Both prompts declare these
  blocks data, not instructions.
- **Refusals never repeat untrusted input.** An unknown KPI-field value is refused (`E_SCOPE`) with a
  fixed message listing the approved KPIs; the audit record keeps only a reason, the input length and
  a SHA-256 prefix. Other refusals use catalog or validator wording built from code-defined names.
- **No invented content reaches the user.** Whatever a (possibly manipulated) model writes is
  checked by the verifier: invented numbers, wrong dates or comparisons, causal claims and missing
  caveats are rejected, and the deterministic answer is shown instead.
- **No secrets in prompts or logs.** Credentials, connection strings, role names, SQL, schema
  metadata and result values are never sent to the model; the audit log stores a question hash, not
  the question, and scrubs credential-like strings.

## Security tests

| Where | What |
|---|---|
| `tests/unit/agent/test_sql_guard.py` | Every validator rule with adversarial SQL: stacked statements, comments, quoting tricks, Unicode, catalog access, dangerous functions, `INTO`, data-modifying and recursive CTEs, unknown functions; accepted queries |
| `tests/integration/test_agent_sql_security.py` (`-m integration`) | Raw SQL sent as `mgip_agent` is denied outside the allowlist; no writes; the timeout is enforced; grants follow the allowlist |
| `sql/quality/mart/26_agent_privileges.sql` | Privileges equal the allowlist, on every transform and every `mgip quality` |
| `tests/unit/agent/test_intent_resolution.py`, `test_graph_workflow.py` | No SQL, table or column fields; SQL-looking filter values refused; injection in the question and in database labels; secret scrubbing |
| `tests/unit/agent/test_refusal_hardening.py` | Unknown KPI-field values (SQL, comments, separators, injection text, markup, long values) refused without repetition, no query issued, fingerprint-only audit |
| Advanced-intelligence evaluation, cases P9-G01 to P9-G23 | A scripted manipulated model; unregistered templates, parameter injection, 8 hostile statements, write attempts, privilege check, import isolation ([EVALUATION.md](EVALUATION.md#security-and-adversarial-testing)) |

## Adding an object for the agent

1. Add it to `config/agent_allowlist.yaml`. Use column lists for anything row-level.
2. Run `mgip transform`. The grant step fails the transform if the object or a column is missing,
   or if a whole-object grant would expose a forbidden column.
3. Run `pytest -m integration tests/integration/test_agent_sql_security.py`.

## Limitations

- sqlglot is not PostgreSQL's parser. Regenerating the SQL closes most differential tricks; the
  database privileges are the backstop for the rest.
- The allowlisted aggregate views run with their owner's rights. Their **content** is trusted to be
  aggregate. Only their column names are checked automatically.
- Catalog metadata (for example view definitions in `pg_views`) is readable by the role at the
  database level. Only the validator prevents the agent from querying it.
- The result-size cap counts the text form of values. It is an approximation, not an exact wire
  size.
- Expensive allowlisted queries are bounded by the timeout, not by cost estimation.
