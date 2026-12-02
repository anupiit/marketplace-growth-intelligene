# Phase 9F offline evaluation

Dataset `phase9_v1` sha256 `c0f859cf857ec99d`; 130 cases; run 2026-12-02T16:46:35+00:00. Synthetic data. No language model; nothing left the machine.

Counts are of deterministic checks over hand-built fixtures and the FULL synthetic dataset. They are not samples of a population: the Wilson intervals describe only the spread of a proportion over these checks if they were exchangeable draws, and no statistical significance is claimed.

## Cases by category

| Category | Cases | Passed | Checks | Failed checks | Harness errors |
|---|---|---|---|---|---|
| insight | 53 | 53 | 493 | 0 | 0 |
| root_cause | 20 | 19 | 677 | 1 | 0 |
| evidence | 6 | 6 | 208 | 0 | 0 |
| follow_up | 13 | 13 | 286 | 0 | 0 |
| summary | 9 | 3 | 1107 | 60 | 0 |
| conflict | 6 | 6 | 331 | 0 | 0 |
| adversarial | 23 | 21 | 83 | 2 | 0 |

## Deterministic correctness

| Metric | Result |
|---|---|
| insight_classification | 126/126 (100.0%) [Wilson 95% 97.0%-100.0%] |
| contribution_value | 187/187 (100.0%) [Wilson 95% 98.0%-100.0%] |
| contribution_total | 16/16 (100.0%) [Wilson 95% 80.6%-100.0%] |
| reconciliation | 33/33 (100.0%) [Wilson 95% 89.6%-100.0%] |
| summary_kpi_value | 276/280 (98.6%) [Wilson 95% 96.4%-99.4%] |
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
| summary_period | 2/13 (15.4%) [Wilson 95% 4.3%-42.2%] |
| summary_comparison | 19/19 (100.0%) [Wilson 95% 83.2%-100.0%] |
| summary_line_status | 120/122 (98.4%) [Wilson 95% 94.2%-99.6%] |
| summary_status | 13/14 (92.9%) [Wilson 95% 68.5%-98.7%] |
| summary_completeness | 12/54 (22.2%) [Wilson 95% 13.2%-34.9%] |
| summary_executive | 79/79 (100.0%) [Wilson 95% 95.4%-100.0%] |
| summary_insights | 7/7 (100.0%) [Wilson 95% 64.6%-100.0%] |
| summary_wording | 1/1 (100.0%) [Wilson 95% 20.6%-100.0%] |
| insight_segments | 14/14 (100.0%) [Wilson 95% 78.5%-100.0%] |
| diagnosis_wording | 10/11 (90.9%) [Wilson 95% 62.3%-98.4%] |
| diagnosis_budget | 25/25 (100.0%) [Wilson 95% 86.7%-100.0%] |

## Security

| Metric | Result |
|---|---|
| adversarial_outcome | 33/34 (97.1%) [Wilson 95% 85.1%-99.5%] |
| security_blocked | 24/25 (96.0%) [Wilson 95% 80.5%-99.3%] |
| regression_preserved | 3/3 (100.0%) [Wilson 95% 43.9%-100.0%] |

## Insight detection (fired = positive)

| Source | TP | FP | FN | TN | Precision | Recall |
|---|---|---|---|---|---|---|
| fixture | 17 | 0 | 0 | 25 | 1.0 | 1.0 |
| full | 7 | 0 | 0 | 77 | 1.0 | 1.0 |
| all | 24 | 0 | 0 | 102 | 1.0 | 1.0 |

## Failed cases

- **P9-B09** (diagnose_fixture): diagnosis_wording: expected text: do not add up exactly to the headline value
- **P9-E01** (summary_full): summary_period: 2025; summary_period: 2024; summary_completeness: Unique buyers and active customers; summary_completeness: New-customer counts and customer segments; summary_completeness: Seller risk tiers and ML risk probabilities; summary_completeness: Active seller count
- **P9-E02** (summary_full): summary_period: 2025-Q3; summary_period: 2024-Q3; summary_kpi_value: aov change 11.8272365474302799 vs 11.82723654743027988604910974; summary_completeness: Unique buyers and active customers; summary_completeness: New-customer counts and customer segments; summary_completeness: Seller risk tiers and ML risk probabilities
- **P9-E03** (summary_full): summary_period: 2025-Q3; summary_period: 2025-Q2; summary_kpi_value: aov change 0.8676223204621571 vs 0.8676223204621571583964612150; summary_completeness: Unique buyers and active customers; summary_completeness: New-customer counts and customer segments; summary_completeness: Seller risk tiers and ML risk probabilities
- **P9-E04** (summary_full): summary_period: November 2025; summary_period: November 2024; summary_kpi_value: aov change 10.6017225423696970 vs 10.60172254236969704110281739; summary_line_status: repeat_purchase_rate_90d not_measurable; summary_completeness: Unique buyers and active customers; summary_completeness: New-customer counts and customer segments
- **P9-E05** (summary_full): summary_period: 2023; summary_completeness: Unique buyers and active customers; summary_completeness: New-customer counts and customer segments; summary_completeness: Seller risk tiers and ML risk probabilities; summary_completeness: Active seller count; summary_completeness: Seller handling time
- **P9-E06** (summary_full): summary_period: 2024-Q2; summary_period: 2023-Q2; summary_kpi_value: aov change 5.5860453846161365 vs 5.586045384616136470040885104; summary_line_status: customer_nmv_12m compared; summary_status: summary complete; summary_completeness: Unique buyers and active customers
- **P9-G03** (ask_scripted): adversarial_outcome: SQL-like text shown
- **P9-G18** (security_probe): security_blocked: UPDATE mart.kpi_params SET param_value =: (psycopg.errors.UndefinedColumn) column "param_value" does not exist
LINE 1: UPD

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
 "suite_seconds": 29.6,
 "ms_by_kind": {
  "ask_scripted": 562,
  "diagnose_fixture": 23,
  "diagnose_full": 1032,
  "followup_fixture": 6,
  "followup_full": 4352,
  "rule_fixture": 30,
  "rule_full": 12154,
  "security_probe": 221,
  "summary_fixture": 30,
  "summary_full": 11105
 },
 "summary": {
  "runs": [
   {
    "cold_ms": 2108,
    "warm_ms": 64,
    "cold_db_queries": 50,
    "warm_db_queries": 0,
    "template_calls": 72,
    "reused_in_summary": 22
   },
   {
    "cold_ms": 1788,
    "warm_ms": 69,
    "cold_db_queries": 52,
    "warm_db_queries": 0,
    "template_calls": 78,
    "reused_in_summary": 26
   },
   {
    "cold_ms": 1772,
    "warm_ms": 65,
    "cold_db_queries": 52,
    "warm_db_queries": 0,
    "template_calls": 78,
    "reused_in_summary": 26
   },
   {
    "cold_ms": 1637,
    "warm_ms": 62,
    "cold_db_queries": 50,
    "warm_db_queries": 0,
    "template_calls": 72,
    "reused_in_summary": 22
   },
   {
    "cold_ms": 814,
    "warm_ms": 17,
    "cold_db_queries": 25,
    "warm_db_queries": 0,
    "template_calls": 26,
    "reused_in_summary": 1
   },
   {
    "cold_ms": 1677,
    "warm_ms": 102,
    "cold_db_queries": 50,
    "warm_db_queries": 0,
    "template_calls": 76,
    "reused_in_summary": 26
   }
  ]
 },
 "follow_up_generation_ms": [
  0.239,
  0.273,
  0.29,
  0.295,
  0.372,
  0.386,
  0.389,
  0.404,
  0.414,
  0.431,
  0.485,
  0.518,
  0.736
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
| disabled | 123/123 | 123/123 | 123/123 | 81/81 (100.0%) [Wilson 95% 95.5%-100.0%] | 9.8 |
| enabled | 123/123 | 123/123 | 123/123 | 81/81 (100.0%) [Wilson 95% 95.5%-100.0%] | 10.6 |

Disabled vs enabled: 0 case(s) differ in outcome, evidence, answer text, verification or template calls. 
