# AI Business Analyst

> All MGIP data is **synthetic**. No live language model has been evaluated: every check described
> here ran offline with a scripted (fake) gateway, and no API key is configured.

The AI Business Analyst answers questions about the 17 approved KPIs. Its design rule is **the
language model proposes; code decides.** The model has exactly two jobs: read a question into a
structured intent, and word an answer in which every number is an evidence placeholder. It never
writes SQL, never sees result values while wording, and cannot add a number, a date, a comparison
or a cause that the evidence does not support.

On top of answering, the analyst offers **advanced business intelligence** (off by default,
`ANALYST_INSIGHTS=false`): rule-based business insights, KPI change diagnosis, validated follow-up
questions, and a business performance summary. None of these uses a language model.

```text
question
  → validate input (NFKC, control characters removed, 1..2000 characters)
  → LLM: IntentProposal (closed enums; no SQL, table or column fields)
  → resolve() against the approved catalog → Plan | Clarification | Refusal
  → approved query templates run as mgip_agent: SQL validator → read-only executor (timeout, row/byte caps)
  → exact-decimal analysis → Evidence items (stable ids, inputs, caveats)
  → LLM: NarrativeDraft with {{evidence}} placeholders only
  → verifier (rules V01–V14); one re-draft; otherwise the deterministic answer
  → AgentResponse + one JSONL audit record (question hash only)
  → optional: insights on the fetched results, validated follow-up questions
```

Security controls (database role, allowlist, SQL validator, executor) are documented separately in
[AGENT_SQL_SECURITY.md](AGENT_SQL_SECURITY.md); the generated catalog of KPIs, aliases and the 59
approved templates in [AGENT_SEMANTIC_LAYER.md](AGENT_SEMANTIC_LAYER.md); evaluation results in
[EVALUATION.md](EVALUATION.md).

## Contents

1. [Modules](#modules)
2. [Question and intent](#question-and-intent)
3. [Semantic resolution](#semantic-resolution)
4. [Approved template selection](#approved-template-selection)
5. [SQL execution and result limits](#sql-execution-and-result-limits)
6. [Deterministic calculations](#deterministic-calculations)
7. [Evidence](#evidence)
8. [Narration and verification](#narration-and-verification)
9. [Deterministic fallback and answer composition](#deterministic-fallback-and-answer-composition)
10. [Outcomes and error codes](#outcomes-and-error-codes)
11. [Audit log](#audit-log)
12. [Business insights](#business-insights)
13. [KPI change diagnosis](#kpi-change-diagnosis)
14. [Follow-up questions](#follow-up-questions)
15. [Business performance summary](#business-performance-summary)
16. [Provider abstraction](#provider-abstraction)
17. [Design rationale and deferred work](#design-rationale-and-deferred-work)
18. [Tests](#tests)
19. [Limitations](#limitations)

## Modules

| Module | Purpose |
|---|---|
| `src/mgip/agent/llm/base.py` | `LlmGateway` interface, `LlmRequest`/`LlmResult`, bounded retries with full-jitter backoff, strict re-validation |
| `src/mgip/agent/llm/__init__.py` | provider registry and factory: key check before SDK import, model-family check  |
| `src/mgip/agent/llm/anthropic.py` | official `anthropic` SDK adapter (`messages.parse`), error mapping |
| `src/mgip/agent/llm/gemini.py` | official `google-genai` SDK adapter (`generate_content`, JSON schema output), error mapping  |
| `src/mgip/agent/llm/schemas.py` | `IntentProposal`, `NarrativeDraft` (closed enums, bounded strings, unknown fields rejected) |
| `src/mgip/agent/llm/errors.py` | `LlmError` with stable codes; retryable or permanent decided by the code |
| `src/mgip/agent/llm/fake.py` | `FakeGateway`: scripted, deterministic, offline (tests) |
| `src/mgip/agent/graph/intent.py` | deterministic validation of the proposal into a plan of approved template calls |
| `src/mgip/agent/graph/prompts.py` | versioned prompts (`PROMPT_VERSION = 7e.1`) and minimal context |
| `src/mgip/agent/graph/workflow.py` | the typed LangGraph `StateGraph` and `AgentResponse` |
| `src/mgip/agent/graph/runtime.py` | default wiring: the only place the graph meets the database (semantic service, read-only executor) |
| `src/mgip/agent/audit.py` | append-only `logs/agent_audit.jsonl` (git-ignored), credential scrubbing |
| `src/mgip/agent/analysis/evidence.py` | `Evidence`, `EvidenceBundle`, `Period`, formatting, stable ids, `safe_text`, analysis caveats |
| `src/mgip/agent/analysis/ops.py` | value, aggregates, pooled ratio, comparison, trend, ranking, contribution |
| `src/mgip/agent/analysis/decomposition.py` | explain-change: additive and rate/mix decomposition |
| `src/mgip/agent/verify.py` | claim verification (rules V01 to V14) and rendering |
| `src/mgip/agent/compose.py` | deterministic draft, verification, fallback, `Answer` (Markdown or structured) |
| `src/mgip/agent/intel/config.py`, `model.py`, `rules.py`, `engine.py` | insight rules, typed insights, the insight engine |
| `src/mgip/agent/intel/diagnose.py`, `execution.py` | KPI change diagnosis; `CachedRunner` (registry check, de-duplication, counts) |
| `src/mgip/agent/intel/followups.py` | follow-up question generation and validation |
| `src/mgip/agent/intel/summary.py` | business performance summary |
| `src/mgip/agent/intel/calibrate.py`, `benchmark.py`, `followup_benchmark.py`, `summary_benchmark.py` | offline FULL-data calibration and measurement |

Boundaries (each checked by a unit test that parses imports): the analysis, verification and
intelligence modules import no SQLAlchemy, psycopg, `mgip.db`, `mgip.agent.sql`, provider SDK or
Streamlit code. The only data access is the injected runner, which is the analyst's own runner.

## Question and intent

The question is normalised (NFKC, control characters removed) and must be 1–2000 characters. The model then fills an `IntentProposal`:

- **intent:** `kpi_definition`, `kpi_value`, `compare_periods`, `trend`, `ranking`, `contribution`,
  `explain_change`, `clarify` or `unsupported`;
- **kpi:** an id, or the user's own words;
- **breakdown:** a closed list;
- **periods:** ISO dates;
- **grain, order, n;**
- **filters:** `top_category`, `seller_id`, `session_dimension` / `dimension_value`,
  `months_since_first_order`, `snapshot_date`.

The schema has **no** SQL, table or column field, and unknown fields are rejected.

### Prompt and context design

- **Intent prompt (stable, cached).** Role and rules, plus a catalog summary built from the semantic layer: KPI id,
  name, aliases, breakdowns, filters, time basis. The dynamic part is only the data window and the
  prompt version.
- **Narration prompt (stable).** Placeholder rules, no digits, no units beside placeholders, wording
  rules for comparisons, superlatives and causality, the caveats to list. Its input is the evidence
  list *without values*: id, metric, operation, unit, period label, sanitised subject, direction,
  rank, available fields.
- **Untrusted data.** The question is wrapped in `<question>` tags (embedded tags are removed) and
  database labels in a JSON `<data>` block. Labels are first passed through `safe_text`, which
  removes braces and angle brackets so a label cannot close the block or forge a placeholder. Both
  prompts declare these blocks to be data, not instructions.
- **Never sent:** credentials, connection strings, role names, SQL, schema or table metadata, file
  paths, customer-level records or result values. A test checks the system prompts for these.

## Semantic resolution

`resolve(proposal, layer)` (`src/mgip/agent/graph/intent.py`) turns the proposal into a `Plan` of approved template calls, a `Clarification` or a `Refusal`. Nothing is guessed:

`resolve()`
decides everything:
- **KPI.** Resolved only by id or an exact catalog alias. Words that cover several KPIs ("revenue",
  "sales", "retention", "delivery", "margin", "conversion", "customer value") get a clarification.
  An unknown name is refused (`E_SCOPE`); it is never guessed.
- **Breakdown and filters.** They must be offered by an approved template (`select_template`). An
  unsupported dimension is **refused with the catalog's reason**; it is never replaced by another one.
  A value for one category, seller or dimension value uses that breakdown's single-row filter. A
  dimension without such a filter (for example one carrier) is refused, with a pointer to the
  breakdown.
- **Periods.** ISO dates are mapped onto each template's own parameters:
  - `period_start` / `period_end`;
  - `month_from` / `month_to` (first-of-month);
  - `cohort_from` / `cohort_to`;
  - snapshots: the snapshot must be the first day of a month, otherwise the analyst asks.

  An invalid or reversed period is refused. A comparison without two periods gets a clarification.
- **Parameters.** All are checked by `bind_params` before anything runs: types, ranges, slugs,
  closed sets, and the approved 20-line minimum.
- **Analysis method.** Additive versus ratio, pooling, and the contribution measure are decided by
  the analysis layer's analysis layer from the approved definitions, never by the model.

## Approved template selection

Only the **59 approved query templates** in `config/agent_query_templates/` can run. Each template
has a fixed SQL body, a declared breakdown and a closed, typed parameter registry. `resolve()` picks
the template with `SemanticLayer.select_template(kpi, breakdown, filters)`: an unsupported KPI ×
dimension or filter combination is refused with the catalog's own reason (for example "splitting an
order-level KPI by seller would double count multi-seller orders"), never substituted.
`bind_params` checks every parameter (types, ranges, slugs, closed sets, the 20-line seller minimum)
and binds typed literals into the parsed template, so user text is never interpolated into SQL.
The full catalog, with every template, alias, caveat and refusal reason, is
[AGENT_SEMANTIC_LAYER.md](AGENT_SEMANTIC_LAYER.md) (generated from the configuration; a unit test
keeps it in sync).

## SQL execution and result limits

Every template call runs through `run_template` as the read-only role `mgip_agent`:

1. The bound SQL passes the sqlglot **validator** (rules R01–R22: one SELECT, no writes, no system
   catalogs, allowlisted relations, columns and functions only, bounded joins and nesting). The
   executed SQL is regenerated from the validated tree.
2. The **executor** accepts only validator output, re-checks the connected role, runs in a
   read-only transaction with a transaction-local `statement_timeout`, fetches through a
   server-side cursor at most `max_rows + 1` rows (to detect truncation), caps the result size
   (`AGENT_MAX_RESULT_BYTES`, default 5 MB) and always rolls back.
3. Database errors map to stable codes (`E_DB_TIMEOUT`, `E_DB_PERMISSION`, `E_DB_OTHER`,
   `E_RESULT_TOO_LARGE`); users never see driver text.

Details and the security tests: [AGENT_SQL_SECURITY.md](AGENT_SQL_SECURITY.md).

## Deterministic calculations

- **No database access.** The analysis layer only receives `TemplateResult` objects, so everything
  stays behind the read-only executor and the agent's privileges. A unit test parses the imports and
  fails if `analysis/`, `verify.py` or `compose.py` import SQLAlchemy, psycopg, `mgip.db` or the
  executor.
- **No KPI is redefined.** Values, numerators and denominators come from the approved SQL. Python
  only re-aggregates them as the KPI definitions require:
  - sums and counts add up;
  - rates and means are **pooled** (sum of numerators / sum of denominators), never averaged or
    summed;
  - the cancellation-reason breakdown shares one denominator, so its values add up to the rate.

  Whether a KPI is additive comes from the definition (does it have a denominator?), never from the
  rows. A rate whose rows are all suppressed can therefore never be mistaken for a sum.
- **Exact arithmetic.** Every operation runs in a 50-significant-digit `Decimal` context. No floats
  are used; PostgreSQL percentiles that arrive as doubles are converted through their shortest exact
  representation. Formatting rounds half-up to the KPI's approved format.
- **NULL is never 0.** A blank value is excluded and flagged (`excluded_rows`, with a caveat), or the
  operation is refused with `E_ANALYSIS`. Missing periods are listed, never zero-filled. An empty
  result is "not measurable", not zero.
- **Partial lists are never treated as complete.** Seller rankings return the top or bottom N of
  many sellers. On such a list, sums, means and pooling are refused, and the minimum of a "highest"
  list (or the maximum of a "lowest" list) is refused. A bottom-N ranking needs a query sorted
  'lowest'. Contributions and decompositions derive an explicit **"all other sellers"** remainder from
  the approved totals.
- **Database text is untrusted data.** Seller, category and dimension names pass through `safe_text`,
  which:
  - applies NFKC normalisation;
  - removes control, format and bidirectional characters;
  - removes the markup and placeholder characters `{ } [ ] < > | `` ` `` * # \`;
  - collapses spaces and limits length to 80 characters.

  Names are substituted only into fixed positions, in a single pass that never re-scans substituted
  text. A name can never become a placeholder, a link or an instruction.

### Supported operations

| Group | Operation | Function | Notes |
|---|---|---|---|
| A. Basic | single KPI value | `ops.kpi_value` | exactly one row; keeps numerator, denominator and period |
| | values per row | `ops.row_values` | breakdowns and series |
| | sum, mean | `ops.aggregate(how="sum" \| "mean")` | additive KPIs on complete results only; refused for rates (use pooling) |
| | min, max | `ops.aggregate(how="min" \| "max")` | any KPI; ties counted; refused where a partial list makes it wrong |
| | count, distinct count | `ops.aggregate(how="count" \| "count_distinct")` | rows, or distinct values of a key column only |
| | pooled ratio | `ops.pooled_ratio` | sum(numerator) / sum(denominator); NULL when the denominator is 0 |
| B. Periods | comparison | `ops.compare` | absolute change (rates in **percentage points**); relative change against \|previous\|; direction; assessment from the KPI direction (`improvement` / `deterioration`); relative change is NULL when the previous value is 0 (flagged) |
| | monthly / quarterly trend | `ops.trend(grain="month" \| "quarter")` | quarters sum (additive) or pool (rates); incomplete quarters flagged; changes only between adjacent periods; gaps counted as "not measurable"; growth and decline counts; largest increase and decrease; change over the whole series. Snapshot series cannot be pooled into quarters |
| C. Contribution | top-N / bottom-N | `ops.rank` | competition ranking (1, 1, 3); ties at the cut-off kept; NULLs excluded |
| | share, cumulative share | `ops.contribution` | sums use values. Rates use `measure="numerator"` or `"denominator"` (pooled components); a rate itself is refused. Checks that the parts reconcile with the total; flags negative parts and a total of zero |
| D. Explain change | additive | `decomposition.explain_change` | change by segment (category, seller, reason, status); the parts add up exactly to the change of the total; optional top-N plus remainder; a segment absent in one period counts as 0 (approved NULL handling for sums), flagged |
| | rate / mix | `decomposition.explain_change` | for rates and means (on-time by carrier, return rate by category): midpoint split into a **mix component** and a **rate component** per segment, exact by construction |

**Rate/mix formula.** The pooled rate is R = Σ wᵢ rᵢ, with weights wᵢ = denᵢ / Σden. Each
segment's contribution is split as:
- mix component = (w₁ − w₀) (r₀ + r₁) / 2
- rate component = (r₁ − r₀) (w₀ + w₁) / 2

Together they equal w₁r₁ − w₀r₀, so the components add up to R₁ − R₀. If a segment exists in only
one period, its rate stands in for the missing one, so its rate component is 0.

On FULL, the residual is below 1e-40. A unit test checks the components against an independent
`Fraction` computation.

**Measured, not causal.** A decomposition shows where a change happened, not why. Every
contribution and decomposition item carries the `measured_not_causal` caveat. The wording says
"accounted for", and the verifier rejects causal language.

**Customer segments.** The approved templates expose customer KPIs by acquisition cohort only. The
decomposition works on any keyed result, but on FULL it is exercised only through the approved templates
(category, seller, cancellation reason, carrier, shipping method, session dimension).

## Evidence

Every computed number is an immutable `Evidence` item.

| Field | Meaning |
|---|---|
| `id` | `ev_` plus 12 hex digits: a SHA-256 of the operation, metric, templates, parameters, subject, period, inputs, value and unit. Stable: the same question over the same data gives the same id |
| `metric_id`, `metric_name` | the KPI (the name comes from the approved catalog) |
| `operation` | `value`, `row_value`, `sum`, `mean`, `min`, `max`, `count_rows`, `count_distinct:<col>`, `pooled_ratio`, `period_value`, `quarter_sum`, `quarter_pooled`, `change_abs`, `change_pct`, `trend_count:<grain>`, `largest_increase`, `largest_decrease`, `rank_top` / `rank_bottom`, `part:` / `share:` / `cumulative_share:<measure>`, `decomposition_value`, `decomposition_total:<method>`, `segment_change:<method>`, `share_of_change`, `mix_component`, `rate_component`, `residual:<method>` |
| `value`, `unit`, `format` | exact `Decimal` (or None = not measurable). Units: `currency`, `ratio`, `count`, `days`, `number`, `share`, `percent_change` or `percentage_points`. `format` is the KPI's approved format |
| `template_ids`, `parameters` | the source templates and their resolved parameters |
| `period` | start, end, label and grain (`range`, `month`, `quarter`, `snapshot`, `cohort` or `comparison`) |
| `subject` | the segment, for example `(("top_category", "electronics"),)` (sanitised text) |
| `numerator`, `denominator` | the pooled components behind the value |
| `inputs` | ids of the evidence this item was computed from (reproducible chain) |
| `direction`, `assessment`, `rank` | for changes and rankings |
| `quality` | `row_count`, `truncated`, `partial_list`, `excluded_rows`, `missing` / `incomplete_period`, `previous_is_zero`, `total_is_zero`, `negative_parts`, `reconciliation_difference`, `*_total_difference`, `ties` |
| `caveats` | caveat ids that must accompany any claim using the item: the KPI's catalog caveats plus analysis caveats (`pooled_ratio`, `measured_not_causal`, `partial_list`, `missing_periods`, `incomplete_period`, `excluded_rows`) |

An `EvidenceBundle` holds the items, the findings in order (`value`, `comparison`, `trend`,
`ranking`, `contribution`, `decomposition`), the caveat texts, the definitions used, the sources
(template, parameters, executed SQL, row count, dataset run) and the template notes.

## Narration and verification

The narration prompt receives the evidence list **without values** (see [prompt and context design](#prompt-and-context-design)). The model returns a `NarrativeDraft` whose numbers are placeholders.

A draft is plain text with placeholders. It may contain **no numbers of its own**.

| Placeholder | Renders |
|---|---|
| `{{ev_…}}` | the formatted value, with the unit and rounding of the KPI format; changes are signed |
| `{{ev_….subject}}` | the segment (sanitised) |
| `{{ev_….period}}` | the period label |
| `{{ev_….metric}}` | the KPI name |
| `{{ev_….rank}}` | the rank, as `#n` |

Each sentence is checked against the evidence it cites:

| Code | Rejects |
|---|---|
| V01 | a placeholder that does not resolve, or malformed braces |
| V02 | any other number: digits, or number words such as "doubled", "half" or "three million" |
| V03 | a percentage not taken from evidence |
| V04 | an evidence value restated in the text with its own rounding, scale or unit (for example "50%" for 0.5) |
| V05 | a date or period (ISO date, year-month, month and year, quarter, year) that does not equal the period of the evidence cited in that sentence (or a bound of it) |
| V06 | comparison words ("increased", "fell", "higher", "more than", …) without change evidence in the sentence |
| V07 | comparison words that contradict the evidence direction, or "improved" / "worsened" against the KPI's assessment |
| V08 | a missing mandatory caveat (the union of the caveats of the evidence cited, plus `synthetic_data`), or an unknown caveat id |
| V09 | a missing or altered synthetic-data disclaimer |
| V10 | causal language: "caused", "because", "due to", "driven by", "led to", "as a result", "explained by", "impact", … |
| V11 | a unit written next to a placeholder (`{{ev}}%`, `${{ev}}`): units always come from the evidence |
| V12 | an empty answer, or a direct answer that cites no evidence |
| V13 | a placeholder field the item does not have (for example the subject of a total) |
| V14 | a superlative ("highest", "top", "largest", …) without ranking, extreme or share evidence |

A failed draft is **never repaired**: numbers are not deleted or replaced. `compose` returns the
deterministic answer instead, sets `used_fallback`, and records the violations in
`rejected_draft_violations`. The deterministic draft goes through the same verifier. If it ever
failed, a fixed "could not be phrased safely" answer with the evidence table would be shown instead.

## Deterministic fallback and answer composition

**Verification is never bypassed.** The model's draft becomes a verifier `Draft`. The disclaimer always
comes from the catalog, never from the model.
- A failing draft is re-requested **once**, with the violation list.
- If it fails again, the analysis layer's deterministic answer is used (`used_fallback`,
  `fallback_reason = verification_failed`).
- If narration is unavailable, the deterministic answer is used with `fallback_reason = E_LLM_*`.

The deterministic answer is itself verified. The model cannot edit verification results: it only
supplies text, and code decides.

`compose(bundle, style="concise" | "detailed", draft=None)` returns an `Answer` with:
1. a direct answer (the first finding);
2. key findings: up to 3 in concise style, all in detailed style;
3. a supporting evidence table: the cited evidence and its input chain, formatted values and sources;
4. the metric definitions used, verbatim from `config/kpi_definitions.yaml`;
5. period and filter context: template, parameters, time basis, rows and dataset run;
6. limitations and caveats: template notes, missing periods, any reconciliation difference, and the
   caveat texts;
7. the synthetic-data disclaimer.

`Answer.to_markdown()` renders it. The wording is fixed and neutral ("accounted for", "a change of",
"increased"/"decreased" only when the evidence direction says so), and every number comes from a
placeholder.

## Outcomes and error codes

| Outcome | When | User sees |
|---|---|---|
| `answered` | a verified answer | the analysis layer's answer (direct answer, findings, evidence, definitions, context, caveats, disclaimer) |
| `clarification` | ambiguous KPI, missing dimension, period or snapshot | one deterministic question (no LLM text) |
| `refused` | unsupported KPI or dimension; invalid filter or period (including outside the data window); unsupported analysis (`E_ANALYSIS`); model refusal | the catalog's or validator's reason |
| `no_data` | a valid request with no matching rows, or only suppressed groups | "not a value of zero" / "suppressed" |
| `error` | LLM timeout, rate limit, unavailable, auth, malformed output; SQL policy rejection; database timeout or permission; empty or overlong input | **"No answer was produced."** with a fixed message; never a business result |

An unknown KPI-field value (for example SQL text placed there by a manipulated model) is refused with a fixed message that never repeats the input; the audit record keeps only its length and a SHA-256 prefix (`refusal.reason = unknown_kpi`).

**Error codes** (`src/mgip/agent/errors.py`, a `StrEnum`; each maps to a fixed user message):

| Group | Codes |
|---|---|
| Input and scope | `E_INPUT` (empty, overlong or unusable question), `E_AMBIGUOUS` (clarification needed), `E_SCOPE` (out of scope or unknown KPI), `E_NO_DATA` (valid request, no rows) |
| Catalog and analysis | `E_TEMPLATE_PARAM` (invalid parameter), `E_UNSUPPORTED` (KPI × breakdown or filter not approved), `E_ANALYSIS` (an analysis the data or definition does not support) |
| SQL and database | `E_SQL_REJECTED` (validator rule ids audited), `E_SECURITY`, `E_DB_TIMEOUT`, `E_DB_PERMISSION` (logged as a security event), `E_DB_OTHER`, `E_RESULT_TOO_LARGE` |
| Language model | `E_LLM_TIMEOUT`, `E_LLM_RATE`, `E_LLM_UNAVAILABLE`, `E_LLM_AUTH`, `E_LLM_REFUSAL`, `E_LLM_SCHEMA`, `E_LLM_CONFIG` |

## Audit log

One JSON line per request:
- `request_id`, timestamp, `prompt_version`;
- `outcome`, `code`, refusal or clarification message;
- `question_sha256` and `question_chars`: **the raw question is not stored**;
- intent, validated KPI, breakdown, template calls (template id and validated parameters), rows per
  call, evidence ids;
- verification result and violations, plus the rejected draft's violations;
- `used_fallback` and `fallback_reason`;
- per LLM call: provider, model, attempts, latency, input / output / cache tokens, provider request
  id;
- per-node timings.

Every string passes through `scrub`, which redacts `sk-ant-…`, `Bearer …`,
`api_key=` / `password=` / `authorization:` and `user:password@` URLs. If writing fails, the
response reports `audit_logged = False` and `audit_error`. The outcome is unchanged; a failed
request stays failed.

The raw question is deliberately not retained.

The log rotates at 10 MB with 5 backups ([OPERATIONS.md](OPERATIONS.md)). With the advanced intelligence enabled, the record also carries `insights` (rule outcomes and insight ids), `follow_ups` (suggestion ids, plan ids, rejection count, errors; never question text) and, for a chosen follow-up, `origin: "follow_up:<id>"`. A refused unknown KPI adds `refusal` (reason, input length, hash prefix).

## Business insights

The engine judges **verified evidence** against **versioned business-materiality thresholds** and
returns typed insights. It answers four questions:

| Question | How |
|---|---|
| What happened? | **Observed** statements: KPI values and changes as evidence placeholders |
| How large is it in business terms? | Materiality thresholds from `config/insight_rules.yaml` (these are **not** significance tests) |
| What supports it? | Evidence ids from the engine's own `EvidenceBundle`; **measured** contributions from `explain_change` / `contribution` |
| What next? | **Hypotheses** (labelled "not established by this data") and **recommendations**, each linked to an executable `IntentProposal` |

Each insight has four kinds of statement: `observed`, `measured`, `hypothesis` and
`recommendation`. Every statement, including the hypotheses and recommendations, is checked by
the **unchanged** verifier (V01–V14, including V10 for causal wording). An insight that
fails verification is never returned (status `rejected`).

```
rule proposals (IntentProposal)
   └─► graph.intent.resolve()          approved templates only; a refusal makes the rule "unavailable"
         └─► injected runner           production: run_template as mgip_agent behind the SQL validator
               └─► analysis ops / explain_change into the engine's OWN EvidenceBundle
                     └─► rule thresholds (config/insight_rules.yaml, version 1)
                           └─► Insight → verify() → InsightReport
```

Identical calls are made once. A failed query makes the rule `not_assessed`; it is never reported as a business finding.

### Insight output

- stable `id`: a hash of the rule, rules version, period pair and named segments;
- `rule_id`, `rules_version`, `title`, `materiality` (`"material"`), `provisional`;
- current and comparison period;
- `kpis`, `value_evidence` (the KPI values), `evidence_ids` (everything cited), `segments`;
- `statements` (classified), `limitations`, `caveat_ids` (all mandatory caveats of the cited
  evidence, including `synthetic_data` and `measured_not_causal`);
- `investigations` (each an `IntentProposal` that resolves to an approved plan);
- `thresholds` (the configured values it was judged against);
- `verification`.

### Rule outcome statuses

| Status | Meaning |
|---|---|
| `fired` | Thresholds met and the insight verified |
| `not_fired` | Assessed; below the thresholds |
| `not_assessed` | The data cannot support a judgement: missing period, unmeasurable value, zero or negative baseline, population below the minimum, or a failed query |
| `unavailable` | The catalog refuses a required breakdown (never worked around) |
| `rejected` | Failed verification (never shown) |
| `not_applicable` | The comparison is shorter than the rule's minimum period (I04 and I05 judge quarters or longer) |

`RuleOutcome.measures` records the quantities each rule compared with its thresholds (diagnostics for calibration, not user-facing text).

### The seven rules

All seven rules use existing approved templates. Thresholds come from [config/insight_rules.yaml](../config/insight_rules.yaml) (**rules version 2**, the current default; version 1 is kept byte-identical in `config/insight_rules_v1.yaml` for reproducibility, and the version is part of every insight id).

#### I01: Net merchandise value changed relative to gross merchandise value

| | Version 1 (kept for reproducibility) | Version 2 (current) |
|---|---|---|
| Quantity | \|%ΔGMV − %ΔNMV\| (percentage points) | relative change of the NMV-to-GMV ratio |
| Fires when | (opposite directions or gap ≥ 5 pp) and both changes material | \|(NMV₁/GMV₁) / (NMV₀/GMV₀) − 1\| ≥ 5 % |
| Title | "GMV and NMV moved differently" | "Net merchandise value changed relative to gross merchandise value" |

**Implementation.**
- The ratio of each period is derived evidence (`nmv_to_gmv_ratio`) whose inputs are that
  period's verified NMV and GMV values.
- `ops.compare` of the two ratios gives the absolute (pp) and relative change.
- The observed statements are the ratio change, then GMV, then NMV, each with its own direction
  word. Simultaneous growth is therefore described as two increases, never as opposite movement.
- The provisional flag (`nmv.monthly` refund maturity) and the context KPIs (cancellation and
  return rate) are unchanged.

**Undefined ratios never produce a finding** (status `not_assessed`):
- GMV missing, zero or negative in either period;
- NMV missing in either period;
- an NMV-to-GMV ratio that is zero or negative in the comparison period, where a relative
  change would be meaningless.

Templates: `gmv.total`, `nmv.total`, context `cancellation_rate.total` and `return_rate.total` (two periods each), `nmv.monthly` (provisional flag). Context KPIs are shown as co-movements, not causes; GMV includes cancelled and returned value by definition.

#### I02: Conversion improved while cart abandonment did not improve or stayed high

| Item | Value |
|---|---|
| Templates | `session_conversion_rate.total`, `cart_abandonment_rate.total` (two periods), `cart_abandonment_rate.monthly` (the `history_months` = 12 months before the current period) |
| Detection | conversion assessment = improvement and material (rate thresholds) **and** (abandonment assessment ≠ improvement **or** current abandonment ≥ median of the 12 monthly values before the period) |
| Interpretation | "≠ improvement" is literal (any non-improving direction). "High" needs all 12 history months; without them an improved abandonment is `not_assessed` |
| Minimum observations | ≥ 500 sessions (conversion) and ≥ 500 cart sessions (abandonment) in both periods |
| Evidence | values, changes, a derived `monthly_median` (inputs: the 12 monthly row values) |
| Limitations | conversion is a lower bound (checkout attribution); the median is a reference level of monthly rates, not a pooled KPI; there is no external benchmark |

#### I03: Seller GMV concentration is high or rising

| Item | Value |
|---|---|
| Templates | `gmv.by_seller` (limit 100, highest) + `gmv.total`, both periods (the resolver's own `explain_change` by seller plan) |
| Detection | top-10 cumulative share ≥ 50 % **or** its increase ≥ 3 pp |
| Minimum observations | ≥ 20 sellers in scope and ≥ 10 rows in both periods |
| Evidence | `cumulative_share:value` at rank 10 (`ops.contribution` with the total), `change_abs` of the shares, a derived `top_group_size`; the three largest sellers' shares as measured statements |
| Limitations | top-N share only; HHI and Gini need the full distribution (templates cap at 100 rows). The top group can be different sellers in each period. The `change_abs` evidence inherits GMV's "higher is better" assessment field; the wording never uses it |

#### I04 / I05: On-time delivery deteriorated by carrier / return rate increased by category

| Item | I04 | I05 |
|---|---|---|
| Templates | `on_time_delivery_rate.by_carrier` ×2 | `return_rate.by_top_category` ×2 |
| Detection | per segment: assessment = deterioration (from the KPI direction) and \|Δ\| ≥ 2 pp | same |
| Minimum observations | ≥ 200 due shipments in both periods per carrier | ≥ 200 mature delivered lines in both periods per category |
| Skipped | segments below the minimum, present in one period only, or unmeasurable (counted in measures, never reported) | same |
| Evidence | segment values, `change_abs`; rate/mix `explain_change` (segment change, rate and mix components, total) | same |
| Missing data | no segment assessable → `not_assessed`; a suppressed or unmeasurable segment drops only the decomposition (stated in the limitations) | same |
| One insight per pair | lists every flagged segment, largest change first | same |

#### I06: One cancellation reason accounts for most of the cancellation-rate change

| Item | Value |
|---|---|
| Templates | `cancellation_rate.by_cancellation_reason` ×2 |
| Detection | rate change material (≥ 1.0 pp and ≥ 5 %, ≥ 500 orders in both periods) **and** the largest `share_of_change` of one reason ≥ 50 % |
| Evidence | additive (shared-denominator) `explain_change`: values, change, the reason's segment change and share of change |

#### I07: Take rate moved mainly through category mix

| Item | Value |
|---|---|
| Templates | `take_rate.by_top_category` ×2, `take_rate.monthly` (provisional flag) |
| Detection | take-rate change material (≥ 1.0 pp and ≥ 5 %) **and** \|Σ mix component\| ≥ \|Σ rate component\| |
| Minimum observations | none: the denominator is money (NMV), so the count minimum does not apply |
| Evidence | rate/mix `explain_change`, derived `mix_component_sum` and `rate_component_sum` (inputs: the segment components) |

**Period rule for I04 and I05.** - `rules.I04.min_period_days` and `rules.I05.min_period_days` are both 89. That is the shortest
  span of three calendar months (February–April in a non-leap year); every calendar quarter is
  90–92 days.
- The check uses the shorter of the two periods.
- A shorter comparison gets the new status **`not_applicable`**. It is distinct from
  `not_assessed`, produces no insight, and also applies to answer-attached questions.
- The 200-observation segment minimum is **unchanged**, as are the insufficient-data paths (no
  segment with the minimum population → `not_assessed`) and the immature-period handling.

### Thresholds (rules version 2)

| Key | Value | Used by |
|---|---|---|
| `materiality.amount.min_relative_change` | 0.05 (5 %) | I01 |
| `materiality.amount.min_abs_share_of_larger` | 0.01 (1 % of the larger value) | I01 |
| `materiality.rate.min_abs_change_pp` | 1.0 pp | I02, I06, I07 |
| `materiality.rate.min_relative_change` | 0.05 | I02, I06, I07 |
| `materiality.rate.min_population` | 500 (count denominators only) | I02, I06 |
| `materiality.segment_rate.min_abs_change_pp` | 2.0 pp | I04, I05 |
| `materiality.segment_rate.min_population` | 200 per segment per period | I04, I05 |
| `rules.I01.criterion` / `min_ratio_change` | `nmv_gmv_ratio` / 0.05 (5 %) | I01 (version 1: `min_relative_gap_pp` 5.0 pp) |
| `rules.I04.min_period_days`, `rules.I05.min_period_days` | 89 | I04, I05 (version 1: 1) |
| `rules.I02.history_months` | 12 | I02 |
| `rules.I03.top_n` / `min_share` / `min_share_change_pp` / `min_sellers_in_scope` | 10 / 0.50 / 3.0 pp / 20 | I03 |
| `rules.I06.min_share_of_change` | 0.50 | I06 |

**Inclusivity and units.**
- All comparisons are inclusive (≥).
- Rates are stored as fractions, so 1 pp = 0.01.

**Two notes found while checking the definitions.**
1. The design's second amount condition (\|Δ\| ≥ 1 % of the larger value) is implied by the 5 %
   relative condition whenever the baseline is positive: \|Δ\| / larger ≥ 0.05 / 1.05 ≈ 4.8 %. It
   is kept as specified and has no effect.
2. The design's "days" threshold (0.25 days) is not used by any insight rule, so it is not in the file.

Changing any value requires a new `version`. The version is part of every insight id.

These are **business-materiality screens, not statistical significance tests**; no p-value or confidence level is computed or implied. Calibration on the FULL dataset is reported in [EVALUATION.md](EVALUATION.md#insight-threshold-calibration).

### Where insights run

| Item | Behaviour |
|---|---|
| `Settings.analyst_insights` / `ANALYST_INSIGHTS` | Default **false** (documented in `.env.example`) |
| `Analyst.insights: InsightEngine \| None = None` | Optional. With `None`, the LangGraph graph has no insight node |
| `insights` node (only when enabled) | Runs after `compose`, only for answered questions. It judges the results **already fetched** (`InsightEngine.from_answer`): no query and no LLM. Any failure leaves the answer untouched and is recorded as `insights.error` in the audit record |
| `AgentResponse.insights: InsightReport \| None = None` | Optional and separate: `to_markdown()`, `answer`, its evidence and its verification are never changed by it |
| Audit record | Carries an `insights` key **only when enabled** |
| `runtime.build_analyst`, `AnalystBackend._analyst` | Pass the engine through when the switch is on |

Answer-attached rules are limited to questions whose results are already a rule's complete input:

| Answered question | Rule |
|---|---|
| `explain_change` GMV by seller | I03 |
| `explain_change` on-time delivery by carrier | I04 |
| `explain_change` return rate by top-level category | I05 |
| `explain_change` cancellation rate by reason | I06 |
| `explain_change` take rate by top-level category | I07 |

I01 and I02 combine several KPIs, so they need their own queries. They run only through
`InsightEngine.run` (the calibration and the business performance summary).

## KPI change diagnosis

Diagnosis shows **where** a KPI changed between two periods, by every approved dimension, with measured contributions. It never says **why**.

### Diagnosis architecture

```
Diagnoser.diagnose(kpi, pair, runner)                                  src/mgip/agent/intel/diagnose.py
  headline:   compare_periods proposal ─► resolve() ─► <kpi>.total ×2 ─► ops.kpi_value / ops.compare
  gate:       insight materiality (amount / rate / days) — below it: no breakdown queries
  dimensions: layer.templates_for(kpi) minus time breakdowns; session dimensions one at a time
  each:       explain_change proposal ─► resolve() ─► approved calls ─► decomposition.explain_change
  output:     DiagnosticReport (own EvidenceBundle) — verified with the unchanged verifier
runner:       CachedRunner (src/mgip/agent/intel/execution.py) — registry check, de-duplication,
              counts and timing; wraps the analyst's own template runner (mgip_agent, SQL validator)
```

**Reused, not duplicated:**
- `graph.intent.resolve` (every query is a resolver plan);
- `ops.kpi_value` and `ops.compare` (headline);
- `decomposition.explain_change` (additive and rate/mix splits, residual, reconciliation);
- the insight materiality thresholds and wording helpers;
- `verify` / `render`, and `compose.EXACT` (the existing 1e-20 exactness tolerance).

**New and derived (each recorded as evidence with its inputs):**
- the sums of positive and of negative contributions;
- the summed own-rate and volume-mix effects;
- the share of absolute segment movement held by the listed segments (used to rank dimensions).

### Supported KPI and dimension combinations

These come from the live catalog. A unit test pins this table, so a catalog change fails the test.

| KPI | Dimensions decomposed | Method | Not decomposed (reason) |
|---|---|---|---|
| gmv, nmv, net_revenue | product category; seller (top 10 shown + "all other sellers") | additive | — |
| take_rate, gross_margin_rate, return_rate | product category | own-rate / volume-mix | seller (a rate over a partial ranking) |
| on_time_delivery_rate | carrier, shipping method | own-rate / volume-mix | seller (same) |
| avg_delivery_days | carrier, shipping method | own-rate / volume-mix | — |
| cancellation_rate | cancellation reason | additive (shared denominator) | — |
| order_count | order status | additive | — |
| session_conversion_rate, cart_abandonment_rate | session channel, device type, landing page type, visitor type (one at a time; whole calendar months only) | own-rate / volume-mix | suppressed groups (below 10 sessions) |
| aov | — | — | `unsupported`: order-level mean, no breakdown template |
| repeat_purchase_rate_90d, cohort_retention_rate, customer_nmv_12m | — | — | `unsupported`: cohort breakdowns only |
| seller_defect_rate | — | — | `unsupported`: partial seller ranking of a snapshot rate |

**No new template, catalog change or permission change was needed.** Nothing was silently added:
no AOV or cohort breakdowns, no seller-level rate decomposition, no HHI or Gini.

### Workflow and statuses

1. **Headline**: `compare_periods` of the KPI total (2 calls).
   - Missing period or failed query → `not_assessed`.
   - Unsupported KPI → `unsupported`, with no query at all.
2. **Materiality gate.** These are the insight thresholds:
   - sums: ≥ 5 % relative;
   - rates: ≥ 1 pp and ≥ 5 %, with ≥ 500 in the denominator;
   - delivery days: ≥ 0.25 days (the design value).

   An immaterial change gives `no_material_change` and **no breakdown queries**.
   - A non-positive baseline makes materiality "not assessable"; the breakdown still runs and the
     report says so.
   - When an insight has already established materiality, the engine calls with
     `require_material=False`.
3. **Dimensions**, in catalog order, are bounded by `diagnostics.max_dimensions` (6) and
   `max_template_calls` (12, including the headline). Each dimension ends with one status:

   | Status | Meaning |
   |---|---|
   | `decomposed` | split computed |
   | `not_decomposable` | e.g. a seller rate, a suppressed or unmeasurable segment, empty rows, or a pair that is not whole months for session templates |
   | `not_examined` | a budget was reached |
   | `unavailable` | the resolver refused |
   | `failed` | the query failed, or the split did not reconcile. Never reported as a finding |
4. **Ranking.** Decomposed dimensions are ordered by the share of absolute segment movement held
   by the listed segments; ties go by label.
5. **Statements**, each verified:
   - observed headline;
   - per dimension: the contributors moving **with** the net change (largest first), then those
     moving **against** it, labelled "moved against the net change"; the positive and negative
     sums; the residual; the own-rate and volume-mix sums; concentration; the net change;
   - a hypothesis that contributions show where the change occurred, not why;
   - recommendations (a monthly trend across both periods; sellers within the first listed
     category; a monthly trend by the leading session dimension), each an `IntentProposal`
     validated by `resolve()`.

### Contribution methodology and edge cases

All handled by the existing `explain_change`; diagnosis only reports what it measured.

**Sums (additive).**
- Each segment contributes its own change.
- A complete breakdown reconciles exactly. Shares of the net change add up to 1, but individual
  shares can exceed 100 % or be negative when segments offset.
- A partial seller ranking shows the top 10 by absolute contribution. The rest of the change is
  "all other sellers" (the residual), so parts plus residual equal the change exactly.

**Rates (own-rate / volume-mix).**
- The midpoint split is mix = (w₁ − w₀)(r₀ + r₁)/2 and own-rate = (r₁ − r₀)(w₀ + w₁)/2.
- Per segment, own-rate + mix = the segment's contribution. Over segments, they add up to the
  pooled rate change.
- Residues from 50-digit division (≤ 7.1e-50 on FULL) are within `compose.EXACT` (1e-20).
  Anything larger is `failed`, never shown.

**Edge cases.**

| Case | Behaviour |
|---|---|
| Positive and negative contributions | Listed separately; offsetting is stated ("segments offset each other") |
| Zero net change | Shares are undefined (`share_id` is None), never forced to 0 % or 100 %; the limitation says so |
| Negative baseline | Relative change uses \|previous\| (analysis layer); materiality is "not assessable" |
| Zero denominators, unmeasurable or suppressed segment | The rate split is refused for that dimension (`not_decomposable`), never zero-filled |
| Segment in one period only | Named in `one_period_segments`. In a complete sum breakdown its missing period counts as 0 (the approved empty-sum rule); in a rate split it contributes through mix only |
| Small denominators | Segments below the 200 segment minimum are named in `small_segments` and flagged as small-sample; they are not dropped, which keeps the split exact |
| Missing period | Headline → `not_assessed`; empty breakdown rows → `not_decomposable` |
| Headline vs breakdown source | If the segment totals differ from the headline total (different approved source views), a limitation says so; the difference is in the evidence quality |

### Integration with insights

- `InsightEngine.run(pair, runner, diagnose=True)` diagnoses each fired insight's KPI through the
  **same** cached runner:

  | Rule | KPI diagnosed |
  |---|---|
  | I01 | NMV |
  | I02 | conversion |
  | I03 | GMV |
  | I04 | on-time delivery |
  | I05 | return rate |
  | I06 | cancellation rate |
  | I07 | take rate |

- The diagnosis is attached as `Insight.diagnosis` (its own bundle) **only if at least one
  dimension decomposed**.
- The answer path is unchanged:
  - The `ANALYST_INSIGHTS` switch is still **off by default**.
  - With it on, the graph's insight step stays zero-query and makes no diagnosis.
  - The answer, its evidence list and its audit record are untouched; a unit test checks the
    identical runner call sequence.
- Diagnostics are on demand only.

## Follow-up questions

After an answer, MGIP suggests a small number of next questions. Every suggestion:

- is an `IntentProposal`, the same structured object the guided UI builds;
- has passed the approved `resolve()` plan builder and further checks before it is shown;
- is executed only when the user chooses it, through the unchanged `Backend.ask_guided`
  (offline gateway → `resolve()` → approved templates as `mgip_agent` behind the SQL validator → analysis-layer
  analysis → `verify()`);
- carries no measured value and no causal claim.

No new SQL template, catalog entry, permission or rules-configuration change was needed.

### Follow-up architecture

```text
answered question (proposal, Plan, verified answer bundle, dataset window)
   + optional InsightReport (insights and their investigations)
   + optional diagnosis DiagnosticReports (ranked dimensions and investigations)
        │
        ▼
FollowUpGenerator.candidates()          fixed relations only; no free text, no LLM
   insight    : insight.investigations, diagnosis dimensions and investigations
   segment    : the lead product category of the answer (drill-down), other approved dimensions
   period     : same period one year earlier, preceding month/quarter/half, trend across both
   related_kpi: fixed RELATED map
        │
        ▼  lazily, in priority order (one per category first, then fill), ≤ max_resolutions
validation   resolve() → Plan ; otherwise dropped with the resolver's reason
             + decomposability (analysis layer), data window, whole months, current plan, already asked,
               duplicates, causal wording
        │
        ▼
FollowUpSet (≤ 3 FollowUp, the rejected candidates with reasons, counts, time)
        │
        ▼  only when the user chooses one
Backend.ask_guided(proposal, origin="follow_up:<id>")   → the normal verified answer
```

| File | Role |
|---|---|
| [intel/followups.py](../src/mgip/agent/intel/followups.py) | `FollowUp`, `Rejected`, `FollowUpSet`, `FollowUpContext`, `FollowUpConfig`, `FollowUpGenerator`; `plan_id`, `diagnosis_id`, `period_label`, `render_question` |
| [intel/followup_benchmark.py](../src/mgip/agent/intel/followup_benchmark.py) | Offline FULL-data measurement and examples (`python -m mgip.agent.intel.followup_benchmark`) |
| [graph/workflow.py](../src/mgip/agent/graph/workflow.py) | Optional `Analyst.followups`; optional `AgentResponse.follow_ups`; the existing optional node also generates follow-ups; a definition answer is routed to it only when the generator is enabled; audit key `follow_ups` only when enabled; `ask(..., origin=)` recorded as `origin` only when given |
| [graph/runtime.py](../src/mgip/agent/graph/runtime.py) | `followups=FollowUpGenerator(layer)` under the **existing** `ANALYST_INSIGHTS` switch (default `false`) |
| [app/services/backend.py](../src/mgip/app/services/backend.py) | `ask_guided(proposal, style, *, origin=None)`; passes the base analyst's generator through |
| [app/screens/analyst.py](../src/mgip/app/screens/analyst.py) | "Suggested next questions" buttons below an answer, shown only when the response carries follow-ups; a click runs `ask_guided` |

The generator imports no database, SQL, provider SDK or UI code (tested). It runs no query: the
answer's queries are byte-identical with the feature on and off (tested).

#### Output model

| `FollowUp` field | Meaning |
|---|---|
| `id` | `fu_` + 12 hex of SHA-256 over (plan id, category, source id). Same inputs, same id |
| `question` | Fixed sentence template over catalog names, approved dimension labels and period labels **read from the resolved plan's bound parameters** |
| `category` | `insight`, `segment`, `period` or `related_kpi` |
| `kpi`, `dimension` | The resolved KPI id and the approved dimension label (`None` for totals and trends) |
| `period`, `comparison_period` | Labels of what the plan covers (e.g. `2025-Q3`, `the 2024 acquisition cohorts`) |
| `source_kind`, `source_id` | `answer` (no id), `insight` (insight id `in_…`) or `diagnosis` (`dg_…`, SHA-256 over KPI, period pair and rules version) |
| `plan_id`, `template_ids` | Reference to the validated plan: `pl_` + 12 hex of SHA-256 over intent, KPI, breakdown, grain, order, n and every `(role, template id, bound parameters)` |
| `rationale` | Why it is relevant, from fixed text; no measured value, no causal verb |
| `proposal` | What `ask_guided` executes |

`FollowUpSet` adds `current_plan_id`, `rejected` (each with a code and reason), `candidates`,
`resolve_calls` and `elapsed_ms`.

### Suggestion categories

| Category | Built from | Example question (real output) |
|---|---|---|
| **insight** (D) | insight insight `investigations`; diagnosis: decomposed dimensions in measured ranking order (an "offsetting" wording when segments moved in both directions) and its `investigations` | "Which carriers accounted for the change in On-Time Delivery Rate (Delivery SLA) between 2024-Q3 and 2025-Q3?" |
| **segment** (A) | Two periods: `explain_change` by every other decomposable approved dimension (in the diagnosis ranking when one exists). One period: shares for additive KPIs, a least-favourable-first ranking for rates. Drill-down: sellers within the lead product category of the verified answer | "Which product categories accounted for the change in Gross Merchandise Value (GMV) between 2024 and 2025?" |
| **period** (B) | One period: the same period a year earlier, and the immediately preceding month / quarter / half-year. Two periods: the monthly trend across both, the preceding period. Trend: the last two full years. Definition: the KPI over the last full year | "How did Gross Merchandise Value (GMV) in 2025-Q3 compare with 2025-Q2?" |
| **related_kpi** (C) | The fixed `RELATED` map below, same periods and (for a single value) the same category filter | "How did Net Merchandise Value (NMV) in 2025 compare with 2024?" |

`RELATED` (every pair is still validated through `resolve()`):

| KPI | Related | Stated relation |
|---|---|---|
| gmv, nmv, net_revenue, take_rate | each other | linked revenue measures (catalog concept *GMV vs NMV vs platform net revenue*) |
| nmv ↔ return_rate | | NMV is net of completed refunds (same concept) |
| session_conversion_rate ↔ cart_abandonment_rate | | the same session funnel |
| on_time_delivery_rate ↔ avg_delivery_days | | delivery performance |
| cancellation_rate ↔ order_count | | the cancellation rate is measured over placed orders |
| return_rate ↔ cancellation_rate | | orders or items customers did not keep |

KPIs without a relation (aov, the three customer cohort KPIs, gross_margin_rate,
seller_defect_rate) receive no related-KPI suggestion. "Did delivery performance deteriorate
alongside customer satisfaction?" is not possible: there is no satisfaction KPI.

#### Ranking and limits

Order: insight → segment → period → related_kpi. The first pass takes **one valid suggestion per
category** (variety), the second fills the remaining slots in priority order. At most **3**
suggestions, at most **16** `resolve()` calls per answer; both are `FollowUpConfig`
fields. Fewer than 3 are shown when fewer are valid: nothing is added to fill a quota.

### Validation workflow

A candidate is shown only if all checks pass, in this order:

| # | Check | Rejection code | Why it exists |
|---|---|---|---|
| 1 | `resolve(proposal)` returns a `Plan` | `refused` / `clarification` | Unsupported KPI, dimension, filter or parameter; ambiguous terms |
| 2 | Not `explain_change` of a rate by seller | `not_decomposable` | It **resolves**, but the analysis layer refuses a rate decomposed over a partial seller ranking (found while building follow-up: plan resolution alone is not enough) |
| 3 | Every period inside the data window | `period_unavailable` | e.g. "2023 vs 2022" when the data starts in 2023 |
| 4 | Month-based templates over whole months (non-trend) | `partial_months` | The monthly templates would silently widen a partial month |
| 5 | Not the answered plan, and not the question text | `duplicate_current` | |
| 6 | Not already asked in this session | `asked` | The UI keeps the answered plan ids (ids only, never text) |
| 7 | Not the same plan as a higher-priority suggestion | `duplicate` | |
| 8 | No causal wording in question or rationale (the verifier's `CAUSAL` pattern) | `causal_wording` | Defence in depth. It caught a real defect during development: the rationale "root-cause exploration" matched `cause`; it now reads "contribution analysis" |

No suggestion is executed to validate it. A chosen suggestion runs through the normal pipeline;
its new answer's `current_plan_id` equals the suggestion's `plan_id` (tested on fake and FULL data).

### Integration and compatibility

- **Switch:** the existing `ANALYST_INSIGHTS` (default `false`) enables both the insight engine and the
  follow-up generator in `build_analyst`. With it off, the graph, the response and the audit record are
  exactly as before (tested): `follow_ups` is `None`, no `follow_ups` or `origin` audit key.
- **Separate output:** `AgentResponse.follow_ups` is a new optional field (default `None`). The
  answer, its evidence bundle and its verification are never touched; nothing is appended to the
  answer's evidence list.
- **No extra queries:** the generator reads the plan, the verified bundle and the dataset window
  already fetched by the intent step.
- **Audit (enabled only):** `follow_ups = {current_plan_id, suggestions: [{id, plan_id, category,
  source_kind, source_id}], rejected (count), resolve_calls, error}`; never question text. A chosen
  follow-up is recorded with `origin: "follow_up:<id>"`.
- **Failure isolation:** an exception in the generator leaves the answer unchanged and is recorded
  as `follow_ups.error` (tested).
- **Provider independence:** the generator is deterministic and offline; there is no LLM variant.

## Business performance summary

The summary answers six business questions in one report, on demand, for a chosen reporting period and its comparison period. It is a **deterministic assembly of verified answers**: every value is the answer the analyst gives to the same approved question, and every sentence about a number is that answer's verified wording.

### Summary architecture

```text
Business Performance Summary screen (only with ANALYST_INSIGHTS=true)
   │  period + comparison, "Build summary" button (on demand)
   ▼
AnalystBackend.summary(pair)  ── window from Backend.window()
   ▼
SummaryService.build(pair, runner=Backend.run, window)
   ├─ check_pair: whole months; current period complete; comparison inside the window?
   ├─ one CachedRunner (diagnosis) over Backend.run (TTL cache) over the production runner
   │      (run_template as mgip_agent behind the SQL validator)
   ├─ per KPI line: IntentProposal(compare_periods | kpi_value) → resolve() → calls
   │      → ops.kpi_value ×2 → ops.compare → compose()          (the analyst's own analysis steps)
   ├─ breakdowns: contribution / ranking proposals → resolve() → ops → compose()
   ├─ provisional flags: the KPI's monthly template (is_refund_mature), as rule I01 does
   ├─ materiality: the insight rate/amount thresholds (rules version 2)
   ├─ InsightEngine.run(pair, same cache, diagnose=True)  (insights + diagnosis)
   ├─ executive summary: material lines (verified text) + insight titles
   └─ FollowUpGenerator per section (follow-up), every summary plan blocked
   ▼
BusinessSummary (sections, lines with their own bundles and answers, insights, follow-ups,
                 limitations, status, query counts)
```

| File | Role |
|---|---|
| [intel/summary.py](../src/mgip/agent/intel/summary.py) | `SECTIONS`, `SummaryService`, `BusinessSummary`, `Section`, `KpiLine`, `Breakdown`, `summary_pair`, `check_pair`, `SummaryPeriodError` |
| [intel/summary_benchmark.py](../src/mgip/agent/intel/summary_benchmark.py) | Cold/warm measurement and examples (`python -m mgip.agent.intel.summary_benchmark`) |
| [app/screens/summary.py](../src/mgip/app/screens/summary.py) | The Business Performance Summary screen |
| [app/services/backend.py](../src/mgip/app/services/backend.py) | `insights_enabled()` and `summary(pair)` on the `Backend` protocol and `AnalystBackend` |
| [app/main.py](../src/mgip/app/main.py) | The page is added to the "AI" group **only** when `backend.insights_enabled()` |

The service imports no database, SQL, provider SDK or UI code (tested). It makes no KPI
arithmetic of its own: a test asserts that each line's evidence bundle equals the bundle of the
analyst's answer to the same question.

### The six sections and their dependencies

| Section | Business question | KPI lines (`compare_periods`) | Breakdowns | Insights | Not available (needs a new approved template) |
|---|---|---|---|---|---|
| Revenue performance | How is marketplace revenue performing? | gmv, nmv, net_revenue, aov, take_rate (`*.total`) | — | I01, I07 | — |
| Customer growth and retention | How are customers behaving? | repeat_purchase_rate_90d, cohort_retention_rate (month 1), customer_nmv_12m (`*.total`, cohort params) | — | — | unique buyers / active customers (design T1); new-customer counts and segments (T2, T3) |
| Seller performance | How are sellers performing? | gross_margin_rate (`.total`); seller_defect_rate (`.total` at the snapshot after each period) | GMV share of the top 10 sellers: `gmv.by_seller` + `gmv.total`, `ops.contribution` per period and analysis `compare` | I03 | seller risk tiers and ML probabilities (T4, T5); active seller count |
| Conversion funnel | Is the conversion funnel improving? | session_conversion_rate, cart_abandonment_rate (`*.total`) | **Sessions** = the denominator of the verified conversion-rate evidence (shown, not recomputed) | I02 | — |
| Operational efficiency | Are operations efficient? | order_count, cancellation_rate (`*.total`) | Orders by status: `order_count.by_order_status`, `ops.contribution` | I06 | seller handling time; complaints (not in the dataset) |
| Delivery and returns | Are delivery and returns within acceptable levels? | on_time_delivery_rate, avg_delivery_days, return_rate (`*.total`) | carriers by on-time rate (lowest first): `on_time_delivery_rate.by_carrier`; categories by return rate (highest first): `return_rate.by_top_category`, analysis `rank` | I04, I05 | return reasons (T6) |

Gaps are **listed in the report, not built**. Each would need a new SQL template, which needs
explicit approval. They do not block the six sections: every section has approved
KPIs. AOV is reported in the Revenue section.

Seller-level rates are never decomposed or invented: the seller section uses pooled rates and
the additive GMV concentration (the same inputs as rule I03).

### Periods and comparison methodology

- **Selection:** a calendar year, quarter or month **fully inside** the data window (the UI lists
  only those). Comparison: the same period one year earlier (default), or the immediately
  preceding period of equal length.
- **Exact boundaries** are shown for both periods. Whole months only, because the session and
  cohort templates are monthly. Anything else raises `SummaryPeriodError` and is never widened.
- **Incomplete periods** (ending on or after the data end) are refused with a message naming the
  data end. Nothing is trimmed silently.
- **Missing comparison:** if the comparison period starts before the data window, every line
  shows the **current value only** (`kpi_value`). There is no change and no zero, and no insight
  is evaluated (insights need two periods). This is stated in the report.
- **Missing rows** (a template returns no rows) mean "no data for this period (not zero)": the
  line is `unavailable`. A **NULL** value (for example censored cohorts) is `not_measurable`.
- **Relative change** is shown only when the comparison value is **positive**. A zero or negative
  base shows the absolute change only, and materiality is "not assessable".
- **Cohort KPIs:** the period selects acquisition cohorts (the catalog's time basis), and recent
  cohorts are censored. 12-month customer value of the latest year is therefore
  `not_measurable`, which makes real summaries `partial` by design.
- **Snapshot KPI:** the seller defect rate is read at the monthly snapshot right after each
  period (for 2025: 2026-01-01 vs 2025-01-01).
- **Provisional:** NMV, net revenue, take rate and gross margin rate carry the catalog concept
  "recent periods are not final". Their monthly template's `is_refund_mature` flag over the current
  period marks the line provisional. If maturity cannot be read, the line is also provisional.

### Evidence and verification

- Each KPI line and breakdown has its **own** `EvidenceBundle` and the verified `Answer`
  (`compose`, `verify`). The card values, the change and the evidence table come from that
  bundle, and evidence ids are kept on the line (`current_id`, `previous_id`, `change_id`,
  `change_pct_id`).
- The **executive summary** contains only:
  - the verified direct answers of the material lines (largest relative change first, at most 2
    per section and 5 in total);
  - the titles of fired insights.
- **Insights** keep their own insight bundle and verification. Each insight is shown in exactly one
  section (its rule's), with its observed, measured, hypothesis and recommendation statements,
  its provisional flag, and its diagnosis diagnosis when one decomposed. No diagnosis is forced on KPIs
  without a fired insight.
- **Follow-ups** pass the follow-up validation. The plans the summary already shows are blocked, and a
  suggestion is never repeated across sections (at most 2 per section).
- **Partial failures** (a failed query, missing rows, an analysis refusal) make the line or
  breakdown `unavailable` with its reason. The section and the summary become `partial` and the
  reason is listed under Limitations. An insight failure leaves the KPI values standing and
  is reported.
- **Materiality** reuses the insight thresholds. It is a business screen, not statistical
  significance, and the report says so.

### Summary screen

- New page **Business Performance Summary** in the "AI" group, registered only when
  `ANALYST_INSIGHTS=true`. With the switch off (the default), the navigation and every existing
  screen are unchanged (tested). If the screen is reached anyway, it shows that it is disabled.
- The screen contains:
  - period type (year, quarter, month), the period and the comparison;
  - the exact boundaries, and a **Build summary** button;
  - the status and the executive summary;
  - per section: KPI cards (the existing `metric` helper and `KpiCard`), provisional and
    material markers, unavailable items with reasons, breakdown expanders, insights with
    diagnoses, and evidence tables;
  - **Suggested next questions**, which run through `ask_guided` and are shown below;
  - limitations and query counts.
- The synthetic-data disclaimer appears at the top and bottom of the screen and of the Markdown
  report.

## Provider abstraction

The AI analyst can use either **Anthropic Claude** or **Google Gemini**. The choice is made in
`.env` only; the analyst graph, the semantic layer, the SQL controls, the verifier, the Streamlit app,
the audit log and the evaluation harness are the same for both.

### How it fits together

```
question ─► LangGraph analyst ─► LlmGateway.decide(request, schema) ─► validated object or LlmError
                                        │  (bounded retries, strict re-validation: base.py)
                        ┌───────────────┴───────────────┐
              AnthropicGateway._call             GeminiGateway._call
              anthropic SDK                      google-genai SDK
              messages.parse + output_config     generate_content + response_json_schema
```

The model only ever **proposes** a structured reading (`IntentProposal`) and **words** an answer
(`NarrativeDraft`). Code validates every field against the approved catalog, runs only approved
templates, computes every number, and verifies every displayed claim. This holds for both providers.

| Concern | Anthropic gateway | Gemini gateway |
|---|---|---|
| SDK | `anthropic` (core dependency) | `google-genai` (optional: `pip install -e ".[gemini]"`) |
| Call | `messages.parse(model, max_tokens=4096, system=[stable + cache_control, dynamic], messages, output_format=Schema, output_config={"effort"})` | `models.generate_content(model, contents, config=GenerateContentConfig(system_instruction, max_output_tokens=4096, response_mime_type="application/json", response_json_schema, candidate_count=1, thinking_config))` |
| Effort or thinking | `output_config.effort` = request effort (`low` intent, `medium` narration) | `thinking_level` LOW or MEDIUM from the same effort; `GEMINI_THINKING=omit` sends none |
| Never sent | temperature, top_p, top_k, tools | temperature, top_p, top_k, tools, safety overrides |
| SDK retries | off (`max_retries=0`) | off (`HttpRetryOptions(attempts=1)`) |
| Timeout | `LLM_TIMEOUT_SECONDS` | the same, sent in milliseconds |
| Key | `ANTHROPIC_API_KEY` (sent as `Authorization: Bearer`) | `GEMINI_API_KEY` (sent as `x-goog-api-key`) |
| Usage mapping | as reported: input, output (thinking included), cache read, cache write | uncached input = prompt − cached; cache read = cached; output = candidates + thoughts |
| Refusal | `stop_reason == "refusal"` | finish reason SAFETY, PROHIBITED_CONTENT, BLOCKLIST, SPII, RECITATION or a blocked prompt |
| Truncated | `stop_reason == "max_tokens"` → malformed | finish reason `MAX_TOKENS` → malformed |

Errors map to the same codes for both providers:

| Condition | Code | Retried by the base gateway |
|---|---|---|
| Timeout (HTTP 408 or 504, client timeout) | `E_LLM_TIMEOUT` | yes |
| Rate limit (429, `RESOURCE_EXHAUSTED`) | `E_LLM_RATE` | yes |
| Connection failure, 5xx, overload | `E_LLM_UNAVAILABLE` | yes |
| Malformed or schema-invalid output, truncation | `E_LLM_SCHEMA` | once |
| Invalid key (401, 403, Gemini `API_KEY_INVALID`) | `E_LLM_AUTH` | no |
| Bad request, unknown model (400, 404) | `E_LLM_CONFIG` | no |
| Safety refusal | `E_LLM_REFUSAL` | no |

No provider message text, and never the key, is put in an error, the audit log or the UI.

### Configure Claude

```powershell
# .env
LLM_PROVIDER=anthropic
LLM_MODEL=claude-sonnet-5-5
ANTHROPIC_API_KEY=<your key>
```

### Configure Gemini

```powershell
pip install -e ".[gemini]"        # official google-genai SDK (already installed in this dev venv)
# .env
LLM_PROVIDER=gemini
LLM_MODEL=gemini-<exact model id>
GEMINI_API_KEY=<your key>
GEMINI_THINKING=level             # or "omit" if the chosen model has no thinking levels
```

Then restart `mgip app`. Status checks, in order:
1. Without a key, the analyst page says which variable is missing. No SDK is imported and nothing is
   sent.
2. A model of the other provider (`LLM_PROVIDER=gemini` with a `claude-` model, or the reverse) is
   refused before any request.
3. A missing SDK is reported with the install command.

**For the evaluation** (`eval/config.yaml`) set `provider`, `model`, that model's list prices and its
context window. The file has a commented template, and **no Gemini prices are pre-filled**: they
were not verified offline and are never guessed. A live stage refuses to run without prices.
`python -m mgip.eval preflight --stage B` lists exactly what is still missing.

| Setting (`.env`) | Default | Use |
|---|---|---|
| `LLM_PROVIDER` | `anthropic` | `anthropic` or `gemini` ; `openai` and `ollama` fail closed with `E_LLM_CONFIG` |
| `LLM_MODEL` | `claude-sonnet-5-5` | approved default, configurable |
| `LLM_TIMEOUT_SECONDS` | 60 | SDK request timeout |
| `LLM_MAX_RETRIES` | 2 | gateway retries after the first attempt |
| `ANTHROPIC_API_KEY` / `GEMINI_API_KEY` | none | `SecretStr`. Read lazily: nothing needs a key until a question is asked |

**Anthropic adapter.** It calls `client.messages.parse(model, max_tokens=4096, system=[stable block
with cache_control, dynamic block], messages, output_format=<Pydantic schema>,
output_config={"effort": ...})`.
- **Never sent:** `temperature`, `top_p`, `top_k`, tools and `tool_choice`. A test asserts that the
  installed SDK's `messages.parse` has no `temperature` parameter.
- **Retries:** the SDK's own retries are off (`max_retries=0`), so retries never compound.
- **Re-validation:** the parsed output is validated again against the schema before anything uses it.

Retries are bounded: at most `LLM_MAX_RETRIES + 1` attempts. Each wait is a random delay between 0 and min(8 s, 0.5 s × 2ⁿ⁻¹). Error details carry the exception type and status only, never provider text or keys.

### Verified offline, and what still needs an API key

| Check | How |
|---|---|
| Request shape for both providers | The real SDK builds each request and sends it to a mock HTTP transport. Tests assert the model, schema, system prompt, output cap, effort or thinking, no sampling parameters, no tools, and the key header (a dummy value) |
| Response parsing and usage mapping | Canned provider responses parsed by the real SDK, including Gemini thought parts and cached or thinking token counts |
| Error mapping | 18 Gemini and 11 Anthropic failure responses (HTTP errors, timeouts, connection errors, safety, truncation, malformed JSON, schema violations) → stable codes; the SDK makes exactly one HTTP request per attempt |
| Retries | Only the base policy retries: 3 HTTP requests for 1 + 2 retries; a malformed output is retried once |
| Whole analyst | A question answered and verified through each provider's real SDK (mock transport) |
| Streamlit | Plain-English questions answered through either provider; the status names the provider |
| Evaluation rehearsal | All 123 cases on the FULL data through each real SDK (mock transport): 123/123 outcomes, 81/81 verified answers, numbers equal the ground truth; Claude also through a throwaway cost ledger with the real limits |
| No key, no import | Without a key, neither SDK is imported (subprocess test) |

These can only be learned from a real model and have **not** been measured:
- **Interpretation quality:** whether the model maps questions to the right KPI, period, dimension
  and filter, asks for clarification when it should, and refuses what it should.
- **Wording quality:** how often its narration passes the verifier on the first draft.
- **Structured output:** whether a given Gemini model honours `response_json_schema` with this schema
  (closed enums, `additionalProperties: false`, nullable fields). The strict re-validation catches any
  deviation as `E_LLM_SCHEMA`.
- **Thinking:** whether the chosen Gemini model accepts `thinking_level` (otherwise set
  `GEMINI_THINKING=omit`).
- **Real token counts, thinking volume, latency and cost:** the projection uses conservative
  estimates.
- **Live error behaviour:** real rate limits, refusals and an invalid-key response.

## Design rationale and deferred work

**Why the analyst is built this way.**
- **Templates, not generated SQL.** Prompts are not a security boundary. Approved templates make
  every query reviewable; the validator and the database role enforce the boundary independently.
- **Deterministic retrieval, not a vector store.** The domain is small and closed (17 KPIs, about
  30 allowlisted objects), so context selection is a deterministic catalog lookup: testable,
  logged and identical on every request (and therefore prompt-cacheable).
- **Structured outputs only.** No tools and no sampling parameters are sent; every field is
  re-validated by code.
- **Audit outside the database.** The agent process must not hold `mgip_app` credentials, so the
  audit is a local append-only JSONL file rather than an `ops` table.
- **Insights are rule results, never LLM output.** An insight is a judgement over existing
  evidence (rule id, evidence ids, thresholds), kept in its own bundle and labelled observed /
  measured / hypothesis / recommendation. No layer states a cause.
- **Materiality, not significance.** Orders, sessions and shipments are not independent draws
  (customers repeat, sessions cluster) and many segments are screened at once, so a p-value would
  overstate certainty. The rules use materiality and minimum-population thresholds, label them as
  such, and never use the words "significant" or "statistically".
- **Same-length periods.** The default comparison is the same period a year earlier, so seasonality
  is not reported as change; the immediately preceding period of equal length is the alternative.
- **Recent periods are provisional.** A current period with an immature refund month marks NMV,
  net revenue, take rate and margin results provisional.
- **Regression safety.** The evaluation compares the answer's evidence bundle exactly, so the
  advanced intelligence never adds evidence to the answer bundle: insights, diagnoses, follow-ups
  and summaries each use their own bundle, behind a switch that is off by default.

**Risks and how they are mitigated:**

| Risk | Mitigation |
|---|---|
| Insights describe the **generator**, not a market (synthetic data) | Disclaimer on every surface; the catalog's synthetic-data caveat is mandatory; no benchmarks |
| Arbitrary thresholds, or alert fatigue | Versioned config; a calibration report before approval; at most 3 follow-ups per answer and 2 per summary section |
| Multiple comparisons: screening many segments finds "something" by chance | Materiality + minimum population + fixed small rule set; labelled "screening"; no significance language |
| Simpson's paradox in rates | Rate/mix decomposition separates within-segment rate from mix (already in 7D) |
| Immature recent months | `is_refund_mature` → provisional flag + existing caveat |
| Correlation read as causation by users | Three labelled layers; V10; investigation prompts phrased as questions |
| Regression in the frozen evaluation | Separate bundles; a switch off by default; protected v1 hashes; the full 123-case evaluation run with the switch on |
| Query latency of the summary (50–52 queries cold) | On demand only; shared cache (0 queries warm); could use `.monthly` templates (one call covers both years) if needed |
| Scope creep | The deferred list below; no new KPIs; templates only with approval |
| Gaps that limit depth | No customer-level, joint-dimension or seller-rate diagnostics; top-N concentration only |

**Query templates proposed but not approved** (each would be a separate, reviewed change):

| Id (proposed) | Source (allowlisted) | Purpose | Notes / open questions |
|---|---|---|---|
| T1 `customer_segments.by_segment` | `v_customer_segment_summary` | RFM segment sizes for the summary's customer section | Already proposed in `app/screens/customers.py`. Point-in-time vs restated must be labelled |
| T2 `customer_churn.state_summary` | `v_customer_state_summary` | Observed churn state at a date | Concept `observed_vs_forward_churn` must be attached |
| T3 `customer_value.by_segment` | `v_customer_value_by_segment` | Value share by segment | Proposed in the app as `customer_segments.value_share` |
| T4 `seller_risk.tier_distribution` | `bi_seller_risk_latest` | Rule-tier counts for the summary's seller section | Concept `rule_tier_vs_ml_probability` |
| T5 `seller_ml_risk.by_seller` | `bi_ml_predictions`, `bi_ml_model_current` | Top estimated-risk sellers | Must be labelled "estimate, not outcome"; model population only |
| T6 `returns.by_return_reason` | `fct_returns` | Return requests by reason | **Not** the approved `return_rate` KPI (different grain: requests, not lines). Needs a definition decision before a template. Recommended: defer |

**Deferred:**

- Causal inference of any kind (experiments, uplift, counterfactuals), and "why" answers.
- Statistical significance testing and p-values.
- ML anomaly detection, forecasting, and LLM-discovered insights.
- LLM wording of insights and follow-ups (it would need a new prompt version and a live evaluation
  with separate approval and budget).
- New KPIs; joint session dimensions; customer-level or seller-rate diagnostics; HHI and Gini.
- Templates T1–T6 above, unless individually approved.
- Scheduled scans, alerting, e-mail digests; Power BI changes; RAG or vector stores; new providers.
- The live evaluation stages B, C and D (they need an API key and written approval).

**Known technical debt** (documented, not changed):

1. [graph/intent.py](../src/mgip/agent/graph/intent.py): the comment "fetch a few extra sellers so
   ties at the cut-off are visible" is attached to the `KEY_FILTER` dict. It describes
   `SELLER_LIMIT_MARGIN`.
2. `take_rate.by_top_category` has no `seller_id` parameter, unlike the other line-level
   `by_top_category` templates (gmv, nmv, net_revenue, gross_margin_rate, return_rate). It may be
   deliberate; confirm before drill-downs rely on it.
3. [eval/dataset.py](../src/mgip/eval/dataset.py) hard-codes `EXPECTED_GROUP_SIZES` and the case-id
   letters, so any extension must use a separate schema.
4. `aov` has no breakdown template, so it can be compared and trended but never diagnosed (this
   follows from the order grain).

## Tests

All offline: no API key, no network, no API charges. Counts and results: [EVALUATION.md](EVALUATION.md).

| Suite | Covers |
|---|---|
| `tests/unit/agent/test_llm_gateway.py` | request shape (structured output, effort, cache control, no temperature, tools or thinking); error mapping; bounded jittered retries; permanent errors not retried; refusal; truncation; malformed output retried once; strict schemas; fake gateway determinism; missing credentials and unknown provider fail closed; no key in `repr` |
| `tests/unit/agent/test_intent_resolution.py` | every intent; aliases; ambiguous and unknown KPIs; refusal reasons from the catalog; no substitution; invalid periods and filters (including SQL-looking values); snapshots; no SQL, table or column fields |
| `tests/unit/agent/test_graph_workflow.py` | every route; LLM wording with placeholders; invented number then fallback after one re-draft; corrected re-draft accepted; dropped caveat; narration outage; intent timeout, rate limit, auth and schema errors; model refusal; SQL rejection and database errors; clarification; refusal; empty and suppressed results; bad input; injection in the question and in database labels; secret scrubbing; audit failure; no database imports in graph or LLM modules; registry-only template ids; decimal formatting |
| `tests/integration/test_agent_graph_dataset.py` (`-m dataset`) | the graph on FULL with the real semantic service as `mgip_agent` and a scripted gateway: value equals the aggregate oracle; all intents verified; no data, refusal and clarification |
| `tests/unit/agent/test_analysis_ops.py` | formatting and half-up rounding; exact decimals; NULL handling; pooled versus averaged rates; shared denominator; partial lists; comparisons (growth, decline, equal, previous zero, missing); percentage points; trends with gaps and incomplete quarters; competition ranking and ties; contribution (complete, partial, zero total, negative parts, reconciliation); the no-database-import check |
| `tests/unit/agent/test_decomposition.py` | exact additive decomposition; absent segments; top-N plus remainder; partial seller lists with totals; the cancellation shared denominator; rate/mix against a `Fraction` oracle; refusals |
| `tests/unit/agent/test_verify_compose.py` | every verification rule; single-pass rendering against injected placeholders; all answer sections; concise versus detailed; fallback without repair; component units against the KPI definitions |
| `tests/integration/test_agent_analysis_dataset.py` (`-m dataset`) | on FULL, through the approved templates as `mgip_agent`: year-on-year GMV, quarterly pooled take rate, monthly cancellation trend, seller ranking, category contribution, and the GMV, net revenue, cancellation and on-time decompositions, each against an independent oracle from the approved aggregates; composition verified; an invented number falls back |
| `tests/unit/intel/test_insight_rules.py`, `test_insight_rules_v2.py` | every rule: positive, negative, inclusive boundaries, zero and negative baselines, missing periods and inputs, small populations, unmeasurable segments, provisional flags; version 1 pinned; version 2 changes and unaffected rules |
| `tests/unit/intel/test_insight_engine.py`, `test_insight_workflow.py` | plans equal the resolver's; unsupported breakdowns are unavailable with no query; de-duplicated calls; failures are not findings; determinism; ids; evidence references; wording rules; executable investigations; separate bundle; import isolation; the switch off by default and the answer unchanged when on |
| `tests/unit/intel/test_diagnose.py` | additive and rate splits; positive, negative and offsetting contributions; zero net change; one-period, small and unmeasurable segments; missing periods; failed queries; unsupported KPIs and dimensions; whole-month session rules; budgets; partial seller rankings with a residual; segments that do not add up to the headline; reconciliation; attachment to insights |
| `tests/unit/intel/test_followups.py`, `test_followups_workflow.py` | candidates per category; every rejection code; ids; determinism; no causal wording; the answer path unchanged with the generator on |
| `tests/unit/intel/test_summary.py`, `test_summary_app.py` | sections, periods, refusals, missing comparison, partial status, evidence equal to the analyst's answer, executive rules, dedup, the screen only behind the switch, cache sharing |
| `tests/unit/agent/test_refusal_hardening.py` | unknown KPI-field values (SQL, comments, separators, injection, markup, long values) refused without being repeated, with no query and a fingerprint-only audit |
| `tests/integration/test_intel_*_dataset.py` (`-m dataset`) | insights, diagnosis, follow-ups and summaries on FULL data through the production runner; the 123 original evaluation cases reproduced with the features enabled |

## Limitations

- **No live model run.** Real intent and wording quality is unmeasured until an approved
  evaluation phase. The fake gateway only proves the plumbing.
- **Clarifications are single-turn.** No conversation memory is kept; the user re-asks with the
  detail.
- **Lexical wording checks.** The verifier's comparison and causality checks are word lists (analysis layer).
  Unusual phrasings are possible; numbers can only come from placeholders.
- **Providers.** Anthropic and Gemini gateways exist (see [Provider abstraction](#provider-abstraction)).
  OpenAI and Ollama fail closed.
- **Relative dates.** Phrases such as "last year" are resolved by the model against the data window.
  Code then checks the dates against the window, but cannot know what the user meant.
- **Audit log.** The file is local and append-only, rotated at 10 MB with 5 backups ([OPERATIONS.md](OPERATIONS.md)).
- **Verifier wording rules are lexical.** Unusual phrasings (paraphrased causality, comparisons
  without the listed words) can slip through. The rule that numbers appear only as placeholders is
  strict.
- **Relative changes of rates.** They are reported alongside percentage points and can look large
  when the base is small. A segment's share of a small net change can exceed 100 % or be negative.
- **No significance testing.** Changes are measured, not tested; synthetic noise is not separated
  from signal.
- **Customer-segment decomposition** has no approved template; it is not exercised on FULL.
- **Partial seller lists.** The template row limit is 100 sellers. Decompositions by seller show sellers
  present in both lists and put everyone else in "all other sellers".
- **Totals versus recomputed rates.** PostgreSQL's NUMERIC division keeps about 20 significant
  digits, so a recomputed rate can differ from the template total beyond the 12th decimal. Only a
  larger difference is flagged.
- **Advanced intelligence.** I02, I03 and I07 never fire on the FULL dataset (tested on fixtures). Concentration is the top-10 share only. Contributions are arithmetic attributions; dimensions are examined one at a time. Seller-level rate decomposition, AOV and cohort-KPI diagnosis, HHI and Gini are not available. Session-dimension diagnosis needs whole calendar months and takes about 10 s cold. Insights are shown on the summary page and recorded in the response and audit log; the analyst screen shows follow-up questions, not insight cards.
- **Follow-ups** use fixed sentence templates and a reviewed `RELATED` table; a validated plan can still end `no_data`.
- **Summary.** Recent cohorts are censored, so recent summaries are `partial` by design; customer, seller-risk and return-reason gaps need new templates.
