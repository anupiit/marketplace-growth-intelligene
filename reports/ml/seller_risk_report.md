# Seller-Risk ML Report (Phase 5C)

> **SYNTHETIC DATA.** Every number below measures how well models recover the data generator's own assumptions. It is **not** evidence of real marketplace predictive performance.

Target: probability that a seller who is **low or medium** at snapshot T enters the approved **high** tier at any of the next 3 monthly snapshots (89-92 days). Negatives need all horizon snapshots classified; immature and insufficient outcomes are excluded.

Selected model (validation PR-AUC): **Logistic regression** `srm-lr-b57f6c2a79d016b5`, training run `b57f6c2a79d016b5`, feature set `4670a4bd16aaa574341a1ca8`.

## Periods and classes

| split | first_snapshot | last_snapshot | snapshots | examples | sellers | positives | negatives | positive_rate | label_horizon_end |
|---|---|---|---|---|---|---|---|---|---|
| train | 2023-06-01 | 2024-09-01 | 16 | 1,683 | 213 | 352 | 1,331 | 0.209 | 2024-12-01 |
| validation | 2024-12-01 | 2025-04-01 | 5 | 990 | 276 | 220 | 770 | 0.222 | 2025-07-01 |
| test | 2025-07-01 | 2025-10-01 | 4 | 947 | 325 | 211 | 736 | 0.223 | 2026-01-01 |

## Test metrics (same rows for every scorer; thresholds chosen on validation)

| scorer | pr_auc | roc_auc | brier | ece | precision | recall | f1 | balanced_accuracy | tp | fp | fn | tn | threshold |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Rule policy (medium = flag) | 0.320 | 0.674 | 0.346 | 0.346 | 0.360 | 0.711 | 0.478 | 0.674 | 150 | 267 | 61 | 469 | 0.500 |
| Rule-margin heuristic | 0.450 | 0.748 | 0.258 | 0.316 | 0.479 | 0.493 | 0.486 | 0.670 | 104 | 113 | 107 | 623 | 0.753 |
| Majority class | 0.223 | 0.500 | 0.173 | 0.014 | n/a | 0.000 | 0.000 | 0.500 | 0 | 0 | 211 | 736 | 0.500 |
| Logistic regression | 0.702 | 0.868 | 0.112 | 0.035 | 0.568 | 0.673 | 0.616 | 0.763 | 142 | 108 | 69 | 628 | 0.338 |
| Random forest | 0.576 | 0.845 | 0.130 | 0.043 | 0.469 | 0.791 | 0.589 | 0.767 | 167 | 189 | 44 | 547 | 0.223 |

Validation metrics:

| scorer | pr_auc | roc_auc | brier | ece | precision | recall | f1 | balanced_accuracy | tp | fp | fn | tn | threshold |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Rule policy (medium = flag) | 0.342 | 0.702 | 0.325 | 0.325 | 0.382 | 0.750 | 0.506 | 0.702 | 165 | 267 | 55 | 503 | 0.500 |
| Rule-margin heuristic | 0.534 | 0.767 | 0.251 | 0.322 | 0.560 | 0.555 | 0.557 | 0.715 | 122 | 96 | 98 | 674 | 0.753 |
| Majority class | 0.222 | 0.500 | 0.173 | 0.013 | n/a | 0.000 | 0.000 | 0.500 | 0 | 0 | 220 | 770 | 0.500 |
| Logistic regression | 0.712 | 0.878 | 0.108 | 0.021 | 0.634 | 0.668 | 0.650 | 0.779 | 147 | 85 | 73 | 685 | 0.338 |
| Random forest | 0.676 | 0.867 | 0.114 | 0.015 | 0.513 | 0.809 | 0.628 | 0.795 | 178 | 169 | 42 | 601 | 0.223 |

PR-AUC is the headline metric: about 22% of examples are positive, so accuracy and ROC-AUC look good even for weak rankings, while PR-AUC shows precision across the recall range. Its no-skill value is the prevalence (the majority-class line). The rule policy and the majority class are not probabilistic, so their Brier/ECE only describe a 0/1 or constant score.

![PR curves](pr_curves.png)

## Comparison (seller-clustered bootstrap, test PR-AUC difference)

| comparison | point | ci_low | ci_high | share_positive | resamples_used |
|---|---|---|---|---|---|
| logistic_regression vs rule_policy | 0.382 | 0.321 | 0.441 | 1.000 | 1,000 |
| logistic_regression vs rule_margin_heuristic | 0.251 | 0.182 | 0.318 | 1.000 | 1,000 |
| logistic_regression vs majority_class | 0.479 | 0.415 | 0.542 | 1.000 | 1,000 |
| random_forest vs rule_policy | 0.255 | 0.188 | 0.328 | 1.000 | 1,000 |
| random_forest vs rule_margin_heuristic | 0.125 | 0.050 | 0.201 | 1.000 | 1,000 |
| random_forest vs majority_class | 0.353 | 0.282 | 0.432 | 1.000 | 1,000 |
| logistic_regression vs random_forest | 0.126 | 0.080 | 0.170 | 1.000 | 1,000 |

## Thresholds and top-k (test, selected model)

| rule | flagged | precision | recall | tp | fp | fn |
|---|---|---|---|---|---|---|
| p >= 0.20 | 368 | 0.457 | 0.796 | 168 | 200 | 43 |
| p >= 0.30 | 286 | 0.542 | 0.735 | 155 | 131 | 56 |
| p >= 0.50 | 158 | 0.709 | 0.531 | 112 | 46 | 99 |
| top 10% | 95 | 0.853 | 0.384 | 81 | 14 | 130 |
| top 20% | 189 | 0.656 | 0.588 | 124 | 65 | 87 |

## Calibration (test)

| bin | n | mean_predicted | observed_rate |
|---|---|---|---|
| 0.0-0.1 | 440 | 0.043 | 0.039 |
| 0.1-0.2 | 139 | 0.142 | 0.187 |
| 0.2-0.3 | 82 | 0.246 | 0.159 |
| 0.3-0.4 | 71 | 0.343 | 0.324 |
| 0.4-0.5 | 57 | 0.449 | 0.351 |
| 0.5-0.6 | 28 | 0.561 | 0.607 |
| 0.6-0.7 | 36 | 0.642 | 0.417 |
| 0.7-0.8 | 31 | 0.755 | 0.742 |
| 0.8-0.9 | 34 | 0.850 | 0.882 |
| 0.9-1.0 | 29 | 0.947 | 0.931 |

![calibration](calibration.png)

## Interpretability

Logistic regression coefficients (standardized inputs; log-odds per SD; top 12):

| feature | coefficient | odds_ratio_per_sd |
|---|---|---|
| num__fault_return_rate | 0.591 | 1.806 |
| num__avg_handling_hours | 0.424 | 1.528 |
| num__avg_rating | -0.323 | 0.724 |
| num__late_handling_rate | 0.210 | 1.234 |
| num__fault_cancel_rate | 0.163 | 1.178 |
| num__policy_fault_return_rate | 0.161 | 1.174 |
| num__negative_review_share | 0.151 | 1.163 |
| num__return_request_rate | 0.144 | 1.155 |
| num__volume_trend | -0.141 | 0.868 |
| num__return_rejected_share | 0.138 | 1.148 |
| log__units_90d | -0.129 | 0.879 |
| log__policy_verified_reviews | -0.118 | 0.889 |

Random forest impurity importance (top 10; biased toward high-cardinality inputs):

| feature | impurity_importance |
|---|---|
| num__fault_return_rate | 0.201 |
| num__avg_handling_hours | 0.118 |
| num__policy_defect_rate | 0.088 |
| num__policy_fault_return_rate | 0.088 |
| num__avg_rating | 0.081 |
| num__negative_review_share | 0.035 |
| num__policy_avg_rating | 0.034 |
| log__delivered_lines | 0.033 |
| num__return_request_rate | 0.030 |
| log__units_90d | 0.029 |

Permutation importance on test (drop in PR-AUC, 10 repeats):

![importance](permutation_importance.png)

| feature | pr_auc_drop_mean | pr_auc_drop_std |
|---|---|---|
| fault_return_rate | 0.125 | 0.022 |
| avg_handling_hours | 0.055 | 0.013 |
| avg_rating | 0.045 | 0.007 |
| late_handling_rate | 0.031 | 0.007 |
| fault_cancel_rate | 0.016 | 0.005 |
| negative_review_share | 0.012 | 0.004 |
| return_request_rate | 0.007 | 0.004 |
| return_rejected_share | 0.005 | 0.004 |
| on_time_rate | 0.004 | 0.002 |
| policy_verified_reviews | 0.002 | 0.002 |

Example seller-level explanations (logistic regression; contribution = coefficient x standardized value):

- **true positive (highest score)**: seller 784 at 2025-07-01 (medium), p = 1.00, outcome 1. Top: num__fault_return_rate +3.61, num__avg_handling_hours +0.57, num__avg_rating +0.52.
- **missed positive (lowest score)**: seller 1054 at 2025-10-01 (low), p = 0.02, outcome 1. Top: num__avg_handling_hours -0.65, num__fault_return_rate -0.49, num__avg_rating -0.43.
- **false positive (highest score)**: seller 643 at 2025-10-01 (medium), p = 0.97, outcome 0. Top: num__avg_handling_hours +1.20, num__late_handling_rate +0.78, num__fault_return_rate +0.50.

## Feature dictionary

| feature | family | unit | definition | missing |
|---|---|---|---|---|
| lines_90d | volume | lines | order lines in W. W = lines ordered in [T - 90 d, T); events count only if timestamped before T | never NULL |
| orders_90d | volume | orders | distinct orders in W | never NULL |
| units_90d | volume | units | sum of quantity in W | never NULL |
| gmv_90d | value | currency | list price x quantity in W | never NULL |
| merchandise_90d | value | currency | line totals after discounts, before refunds | never NULL |
| avg_line_value | value | currency | merchandise_90d / lines_90d | NULL if no lines |
| volume_trend | trend | ratio | (lines in last 30 d - lines in first 30 d of W) / lines_90d | NULL if no lines |
| multi_seller_line_share | composition | ratio | share of W lines on multi-seller orders | NULL if no lines |
| cancelled_line_rate | cancellation | ratio | W lines whose order was cancelled before T | NULL if no lines |
| fault_cancel_rate | cancellation | ratio | attributed seller-fault (single-seller OOS) cancellation before T | NULL if no lines |
| handling_due_lines | handling | lines | W lines whose handling deadline passed before T | never NULL |
| late_handling_rate | handling | ratio | approved late rule (COD/prepaid clock) / handling_due_lines | NULL if none due |
| open_overdue_share | handling | ratio | deadline passed, unshipped and order open at T / handling_due_lines | NULL if none due |
| avg_handling_hours | handling | hours | mean shipped_ts - handling start, lines shipped before T | NULL if none shipped |
| delivered_lines | returns | lines | W lines delivered before T | never NULL |
| fault_return_rate | returns | ratio | seller-fault requests before T not rejected before T / delivered_lines | NULL if none delivered |
| return_request_rate | returns | ratio | any-reason requests before T not rejected before T / delivered_lines | NULL if none delivered |
| return_rejected_share | returns | ratio | requests rejected before T / requested before T (dated lifecycle rows) | NULL if no request |
| verified_reviews | reviews | reviews | verified reviews on W lines posted before T | never NULL |
| review_rate | reviews | ratio | verified_reviews / delivered_lines | NULL if none delivered |
| avg_rating | reviews | stars | mean rating of those reviews | NULL if no review |
| negative_review_share | reviews | ratio | share of those reviews with rating <= 2 | NULL if no review |
| due_shipments | delivery | shipments | W shipments delivered before T or promised before T | never NULL |
| on_time_rate | delivery | ratio | delivered before T on/before promised date / due_shipments | NULL if none due |
| avg_delivery_days | delivery | days | mean delivered_ts - order_ts, delivered before T | NULL if none delivered |
| top_category_share | composition | ratio | share of W lines in the main top-level category | NULL if no lines |
| category_count | composition | categories | distinct top-level categories in W | never NULL |
| tenure_days | seller | days | floor((T - onboarded_ts) / 1 day) | never NULL |
| policy_lines | policy | lines | approved rule window lines at T ([T-120 d, T-30 d)) | never NULL |
| policy_defect_rate | policy | ratio | approved point-in-time seller_defect_rate at T | NULL below 20 lines |
| policy_cancellation_rate | policy | ratio | approved seller_cancellation_rate at T | NULL below 20 lines |
| policy_late_handling_rate | policy | ratio | approved late_handling_rate at T | NULL below 20 lines |
| policy_fault_return_rate | policy | ratio | approved seller_fault_return_rate at T | NULL below 20 lines |
| policy_avg_rating | policy | stars | approved avg_verified_rating at T | NULL below 20 lines or no review |
| policy_verified_reviews | policy | reviews | approved verified_reviews at T | never NULL |
| main_top_category | composition | category | top-level category with most W lines (tie: lowest id) | NULL if no lines -> 'none' |

## Limitations

- Synthetic data: seller behaviour follows generator assumptions (latent quality drives returns, handling time and ratings), so the task may be easier than in reality.
- The approved tier is computed on a window lagged by the 30-day return window. Part of the future tier is therefore already ordered (not yet matured) at T, and the model partly anticipates the policy's own lag. That is legitimate (only pre-T events are used), but it inflates predictability.
- Monthly examples of the same seller overlap heavily; effective sample size is far below the row count. Comparisons use a seller-clustered bootstrap for that reason.
- The best logistic C lies at the edge of the pre-registered grid; the grid was not widened after the test results were seen.
- Probabilities are risk estimates on synthetic data, not guarantees. Deployment would need real data, retraining and external validation.
