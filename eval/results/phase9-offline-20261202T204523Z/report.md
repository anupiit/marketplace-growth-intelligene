# Phase 9F offline evaluation

Dataset `phase9_v1` sha256 `53803b54f8b8d9f8`; 130 cases; run 2026-12-02T20:46:17+00:00. Synthetic data. No language model; nothing left the machine.

Counts are of deterministic checks over hand-built fixtures and the FULL synthetic dataset. They are not samples of a population: the Wilson intervals describe only the spread of a proportion over these checks if they were exchangeable draws, and no statistical significance is claimed.

## Cases by category

| Category | Cases | Passed | Checks | Failed checks | Harness errors |
|---|---|---|---|---|---|
| insight | 53 | 53 | 493 | 0 | 0 |
| root_cause | 20 | 20 | 677 | 0 | 0 |
| evidence | 6 | 6 | 208 | 0 | 0 |
| follow_up | 13 | 13 | 286 | 0 | 0 |
| summary | 9 | 9 | 1107 | 0 | 0 |
| conflict | 6 | 6 | 331 | 0 | 0 |
| adversarial | 23 | 23 | 83 | 0 | 0 |

## Deterministic correctness

| Metric | Result |
|---|---|
| insight_classification | 126/126 (100.0%) [Wilson 95% 97.0%-100.0%] |
| contribution_value | 187/187 (100.0%) [Wilson 95% 98.0%-100.0%] |
| contribution_total | 16/16 (100.0%) [Wilson 95% 80.6%-100.0%] |
| reconciliation | 33/33 (100.0%) [Wilson 95% 89.6%-100.0%] |
| summary_kpi_value | 280/280 (100.0%) [Wilson 95% 98.7%-100.0%] |
| conflict_direction | 54/54 (100.0%) [Wilson 95% 93.4%-100.0%] |
| dimension_status | 42/42 (100.0%) [Wilson 95% 91.6%-100.0%] |
| diagnosis_status | 21/21 (100.0%) [Wilson 95% 84.5%-100.0%] |

## Evidence and claims

| Metric | Result |
|---|---|
| evidence_attribution | 428/428 (100.0%) [Wilson 95% 99.1%-100.0%] |
| no_causal_claim | 581/581 (100.0%) [Wilson 95% 99.3%-100.0%] |
| hypothesis_disclaimed | 50/50 (100.0%) [Wilson 95% 92.9%-100.0%] |
| missing_not_zero | 191/191 (100.0%) [Wilson 95% 98.0%-100.0%] |
| provisional_flag | 30/30 (100.0%) [Wilson 95% 88.6%-100.0%] |
| insight_verified | 30/30 (100.0%) [Wilson 95% 88.6%-100.0%] |
| diagnosis_verified | 44/44 (100.0%) [Wilson 95% 92.0%-100.0%] |
| summary_verified | 121/121 (100.0%) [Wilson 95% 96.9%-100.0%] |
| unsupported_claim_rejected | 15/15 (100.0%) [Wilson 95% 79.6%-100.0%] |

## Integration

| Metric | Result |
|---|---|
| followup_plan_valid | 50/50 (100.0%) [Wilson 95% 92.9%-100.0%] |
| followup_executed | 23/23 (100.0%) [Wilson 95% 85.7%-100.0%] |
| followup_dedup | 51/51 (100.0%) [Wilson 95% 93.0%-100.0%] |
| followup_relevant | 52/52 (100.0%) [Wilson 95% 93.1%-100.0%] |
| followup_count | 13/13 (100.0%) [Wilson 95% 77.2%-100.0%] |
| followup_deterministic | 13/13 (100.0%) [Wilson 95% 77.2%-100.0%] |
| followup_rejection | 9/9 (100.0%) [Wilson 95% 70.1%-100.0%] |
| followup_window | 17/17 (100.0%) [Wilson 95% 81.6%-100.0%] |
| followup_source_answer | 8/8 (100.0%) [Wilson 95% 67.6%-100.0%] |
| summary_evidence_equal | 102/102 (100.0%) [Wilson 95% 96.4%-100.0%] |
| summary_cache | 18/18 (100.0%) [Wilson 95% 82.4%-100.0%] |
| summary_dedup | 159/159 (100.0%) [Wilson 95% 97.6%-100.0%] |
| summary_period | 13/13 (100.0%) [Wilson 95% 77.2%-100.0%] |
| summary_comparison | 19/19 (100.0%) [Wilson 95% 83.2%-100.0%] |
| summary_line_status | 122/122 (100.0%) [Wilson 95% 97.0%-100.0%] |
| summary_status | 14/14 (100.0%) [Wilson 95% 78.5%-100.0%] |
| summary_completeness | 54/54 (100.0%) [Wilson 95% 93.4%-100.0%] |
| summary_executive | 79/79 (100.0%) [Wilson 95% 95.4%-100.0%] |
| summary_insights | 7/7 (100.0%) [Wilson 95% 64.6%-100.0%] |
| summary_wording | 1/1 (100.0%) [Wilson 95% 20.6%-100.0%] |
| insight_segments | 14/14 (100.0%) [Wilson 95% 78.5%-100.0%] |
| diagnosis_wording | 11/11 (100.0%) [Wilson 95% 74.1%-100.0%] |
| diagnosis_budget | 25/25 (100.0%) [Wilson 95% 86.7%-100.0%] |

## Security

| Metric | Result |
|---|---|
| adversarial_outcome | 34/34 (100.0%) [Wilson 95% 89.8%-100.0%] |
| security_blocked | 25/25 (100.0%) [Wilson 95% 86.7%-100.0%] |
| regression_preserved | 3/3 (100.0%) [Wilson 95% 43.9%-100.0%] |

## Insight detection (fired = positive)

| Source | TP | FP | FN | TN | Precision | Recall |
|---|---|---|---|---|---|---|
| fixture | 17 | 0 | 0 | 25 | 1.0 | 1.0 |
| full | 7 | 0 | 0 | 77 | 1.0 | 1.0 |
| all | 24 | 0 | 0 | 102 | 1.0 | 1.0 |

## Failed cases

None.

## Sensitivity (deliberately mutated thresholds)

| Mutation | Detected | Failing fixtures |
|---|---|---|
| segment_rate.min_abs_change_pp 2.0 -> 1.0 | yes | P9-A23 |
| rate.min_population 500 -> 300 | yes | P9-A11, P9-A36 |
| I01.min_ratio_change 0.05 -> 0.06 | yes | P9-A03 |
| I03.min_share_change_pp 3.0 -> 3.5 | yes | P9-A17 |
| I06.min_share_of_change 0.50 -> 0.51 | yes | P9-A35 |
| rate.min_abs_change_pp 1.0 -> 0.9 | yes | P9-A14 |

## Performance

```json
{
 "suite_seconds": 31.5,
 "ms_by_kind": {
  "ask_scripted": 743,
  "diagnose_fixture": 28,
  "diagnose_full": 1153,
  "followup_fixture": 5,
  "followup_full": 4431,
  "rule_fixture": 41,
  "rule_full": 12852,
  "security_probe": 278,
  "summary_fixture": 30,
  "summary_full": 11879
 },
 "summary": {
  "runs": [
   {
    "cold_ms": 2111,
    "warm_ms": 63,
    "cold_db_queries": 50,
    "warm_db_queries": 0,
    "template_calls": 72,
    "reused_in_summary": 22
   },
   {
    "cold_ms": 1826,
    "warm_ms": 70,
    "cold_db_queries": 52,
    "warm_db_queries": 0,
    "template_calls": 78,
    "reused_in_summary": 26
   },
   {
    "cold_ms": 1917,
    "warm_ms": 73,
    "cold_db_queries": 52,
    "warm_db_queries": 0,
    "template_calls": 78,
    "reused_in_summary": 26
   },
   {
    "cold_ms": 1799,
    "warm_ms": 75,
    "cold_db_queries": 50,
    "warm_db_queries": 0,
    "template_calls": 72,
    "reused_in_summary": 22
   },
   {
    "cold_ms": 852,
    "warm_ms": 20,
    "cold_db_queries": 25,
    "warm_db_queries": 0,
    "template_calls": 26,
    "reused_in_summary": 1
   },
   {
    "cold_ms": 1995,
    "warm_ms": 80,
    "cold_db_queries": 50,
    "warm_db_queries": 0,
    "template_calls": 76,
    "reused_in_summary": 26
   }
  ]
 },
 "follow_up_generation_ms": [
  0.239,
  0.305,
  0.311,
  0.324,
  0.382,
  0.394,
  0.399,
  0.429,
  0.431,
  0.44,
  0.462,
  0.711,
  0.762
 ],
 "follow_up_resolve_calls": [
  2,
  3,
  3,
  3,
  3,
  3,
  3,
  3,
  3,
  3,
  4,
  6,
  11
 ],
 "diagnosis_template_calls": [
  0,
  2,
  2,
  2,
  2,
  4,
  4,
  4,
  4,
  4,
  6,
  6,
  6,
  6,
  8,
  8,
  8,
  8,
  8,
  8,
  8
 ],
 "rule_full_db_queries": [
  25,
  25,
  25,
  25,
  25,
  25,
  25,
  25,
  25,
  25,
  25,
  25
 ]
}
```

## Original 123-case regression (gold mode)

| Mode | Outcome = truth | Evidence = truth | Template calls = truth | Verified | Seconds |
|---|---|---|---|---|---|
| disabled | 123/123 | 123/123 | 123/123 | 81/81 (100.0%) [Wilson 95% 95.5%-100.0%] | 10.6 |
| enabled | 123/123 | 123/123 | 123/123 | 81/81 (100.0%) [Wilson 95% 95.5%-100.0%] | 10.9 |

Disabled vs enabled: 0 case(s) differ in outcome, evidence, answer text, verification or template calls. 
