# Seller-risk machine learning

> **SYNTHETIC DATA.** Model metrics measure how well the generator's own assumptions can be
> recovered. They do **not** establish real marketplace predictive performance. Generator
> assumptions (latent seller quality driving returns, handling time and ratings) may make the task
> easier or harder than real operations. Any deployment would need real data, retraining and
> external validation. Predictions are risk estimates, not guarantees.

```powershell
mgip transform                         # builds mart.ml_seller_features / ml_seller_risk_labels (point-in-time)
mgip ml train                          # chronological split, baselines, LR + RF, registry, reports/ml/
mgip ml predict --model-version <v>    # scores the latest snapshot with a hash-verified artifact
pytest -m integration tests/integration/test_seller_risk_ml.py
```

Configuration: [config/seller_risk_ml.yaml](../config/seller_risk_ml.yaml). The approved policy
([config/seller_risk_rules.yaml](../config/seller_risk_rules.yaml)) is read, never changed.

## Target

**P(a seller who is low or medium at snapshot T is in the approved `high` tier at T+1, T+2 or T+3
months)**, where T is a monthly snapshot.

- **Horizon:** on the monthly policy grid the 90-day horizon is the next 3 snapshots (89–92 days).
  The literal "≤ 90 days" would give only 1–3 checks (decision of 2026-11-21).
- **High risk:** the approved rule tier (90-day window lagged by the 30-day return window, 20-line
  minimum, thresholds, precedence), read from `mart.seller_risk_rule_tiers`. It is not re-implemented.
- **Entering the target state:** the seller's tier is `high` at any horizon snapshot.
  `first_high_snapshot` records the first one.

| Outcome (`ml_seller_risk_labels.outcome`) | Meaning | Training label |
|---|---|---|
| `positive` | `high` at ≥ 1 horizon snapshot | 1 (if in population) |
| `negative` | all 3 horizon snapshots classified low/medium | 0 (if in population) |
| `insufficient_outcome` | no `high`, but ≥ 1 horizon snapshot below 20 lines | **NULL**, never negative |
| `immature` | T + 3 months after the data-end snapshot | **NULL** |

**Population** (`in_population`): sellers that are low or medium at T. Others are reported but not
trained on:
- Sellers already `high` at T have a different task (continuation of high risk).
- Sellers with `insufficient_data` at T can't be scored by the rule baseline, and their first
  classification is a different event.

## Features (`mart.ml_seller_features`, point-in-time)

Every value uses only events **strictly before T**:
- **Window W:** lines ordered in [T − 90 d, T).
- **Line events:** cancellations, shipping, delivery, return requests and rejections, and verified
  reviews count only if timestamped before T.
- **Legacy rows:** lifecycle rows without dates follow the legacy-row rule ([DATA_PLATFORM.md](DATA_PLATFORM.md#return-and-cancellation-lifecycle)).
- **Recomputed, not copied:** data-end flags are recomputed from timestamps.
- **`policy_*` columns:** the approved point-in-time rule metrics at T. The tier itself is never a
  feature.
- **Missing values:** a ratio with an empty denominator is NULL, which means "no observation".
  Models impute the median **and** add a missing-indicator column. Nothing is fabricated.

| Feature | Family | Unit | Definition | When NULL |
|---|---|---|---|---|
| `lines_90d` | volume | lines | lines in W | never |
| `orders_90d` | volume | orders | distinct orders in W | never |
| `units_90d` | volume | units | sum of quantity | never |
| `gmv_90d` | value | currency | list price × quantity | never |
| `merchandise_90d` | value | currency | after discounts, before refunds | never |
| `avg_line_value` | value | currency | merchandise / lines | no lines |
| `volume_trend` | trend | ratio | (last 30 d − first 30 d of W) / lines | no lines |
| `multi_seller_line_share` | composition | ratio | lines on multi-seller orders | no lines |
| `cancelled_line_rate` | cancellation | ratio | order cancelled before T | no lines |
| `fault_cancel_rate` | cancellation | ratio | attributed seller-fault (single-seller OOS) cancellation before T | no lines |
| `handling_due_lines` | handling | lines | handling deadline before T | never |
| `late_handling_rate` | handling | ratio | approved late rule (COD/prepaid clock) / due | none due |
| `open_overdue_share` | handling | ratio | deadline passed, unshipped, order open at T / due | none due |
| `avg_handling_hours` | handling | hours | shipped − handling start (shipped before T) | none shipped |
| `delivered_lines` | returns | lines | delivered before T | never |
| `fault_return_rate` | returns | ratio | seller-fault requests before T, not rejected before T / delivered | none delivered |
| `return_request_rate` | returns | ratio | any-reason request, not rejected before T / delivered | none delivered |
| `return_rejected_share` | returns | ratio | rejected before T / requested before T (dated rows) | no request |
| `verified_reviews` | reviews | reviews | verified reviews on W lines before T | never |
| `review_rate` | reviews | ratio | reviews / delivered | none delivered |
| `avg_rating` | reviews | stars | mean rating | no review |
| `negative_review_share` | reviews | ratio | rating ≤ 2 share | no review |
| `due_shipments` | delivery | shipments | delivered before T, or promised before T | never |
| `on_time_rate` | delivery | ratio | delivered before T on/before the promised date / due | none due |
| `avg_delivery_days` | delivery | days | delivered − ordered (delivered before T) | none delivered |
| `main_top_category` | composition | category | most lines in W (one-hot; unseen → ignored) | no lines → `none` |
| `top_category_share` | composition | ratio | lines in that category / lines | no lines |
| `category_count` | composition | categories | distinct top-level categories | never |
| `tenure_days` | seller | days | floor((T − onboarded_ts) / 1 d) | never |
| `policy_lines`, `policy_defect_rate`, `policy_cancellation_rate`, `policy_late_handling_rate`, `policy_fault_return_rate`, `policy_avg_rating`, `policy_verified_reviews` | policy | – | approved rule metrics at T ([T − 120 d, T − 30 d)) | below 20 lines (or no review) |

**Auxiliary, not inputs:** `lines_recent` and `lines_early` (the components of `volume_trend`).

**Excluded:**
- identifiers and dates;
- the rule tier and every label column;
- `seller_tier`: static, with no effective date, and generated as latent quality plus noise, so it is
  an unverifiable proxy of the hidden truth;
- `product_count`, `active_product_count` and `is_active`: data-end values;
- all `_truth` data.

A unit test checks that the table, the dictionary and these exclusions agree.

## Split, models and evaluation

- **Chronological split by T:** train 2023-06 → 2024-09, validation 2024-12 → 2025-04, test
  2025-07 → 2025-10.
  - Each split's 3-month label horizon ends at or before the next split begins. The config
    validator and `check_split` both enforce this, and also enforce that no seller-snapshot appears
    in two splits.
  - Sellers recur across splits; this is forecasting over time, not a random split.
- **Baselines:**
  - the **rule policy** (medium at T ⇒ flagged);
  - a **rule-margin heuristic** (closeness to the nearest approved *high* threshold; not approved
    policy);
  - the **majority class**.
- **Models:** scikit-learn pipelines (median imputation with missing indicators; log1p on counts and
  money; scaling for LR; one-hot category).
  - **Logistic Regression:** balanced class weights, C grid.
  - **Random Forest:** balanced subsample, depth and leaf grid.
  - Everything is fitted on train. Hyperparameters are selected on validation PR-AUC.
  - **Calibration:** sigmoid, fitted on validation predictions.
  - **Decision threshold:** max F1 on validation, then frozen.
  - **Test:** evaluated once.
- **Metrics:** confusion matrix, precision, recall, F1, balanced accuracy, PR-AUC, ROC-AUC, Brier,
  ECE, calibration table, fixed thresholds and top-k.
  - Model-vs-baseline differences use a **seller-clustered bootstrap**, because a seller's monthly
    examples are strongly correlated.
  - **PR-AUC** is the headline metric. With ~22% positives, ROC-AUC and accuracy flatter weak
    rankings, while PR-AUC's no-skill level is the prevalence.

## Registry and traceability (`sql/ddl/005_ml_registry.sql`, schema migration `ml-1`)

| Table (mart; read-only for `mgip_bi` / `mgip_agent`) | Content |
|---|---|
| `ml_feature_sets` | content-hashed feature set id, dataset run, transform run, schema version, columns, MD5s |
| `ml_training_runs` | deterministic run id (feature set + config hash + seed), periods, split counts, library versions, timings, selected model |
| `ml_model_versions` | model version, parameters (chosen and full sklearn), calibration, threshold, artifact path and SHA-256 |
| `ml_evaluation_metrics` | every metric × scorer × split (validation, test) |
| `ml_predictions` | probability, flag, split, observed label, model version and feature set id per seller × snapshot |

- **Artifacts:** `models/seller_risk/<model_version>/model.joblib` plus `metadata.json` (git-ignored;
  reproducible).
- **Loading:** an artifact is loaded only if its SHA-256 matches and its input columns equal the
  current feature schema.
- **Monitoring:** `ops.pipeline_runs` records `ml_train` and `ml_predict`.
- **Access:** no grants changed. `mgip_agent` still has no access to `core` or `ops`.

## Results (FULL `full_s42_c`, training run `b57f6c2a79d016b5`; SYNTHETIC)

| Split | Snapshots T | Examples | Sellers | Positives | Rate |
|---|---|---:|---:|---:|---:|
| train | 2023-06-01 … 2024-09-01 (16) | 1,683 | 213 | 352 | 20.9% |
| validation | 2024-12-01 … 2025-04-01 (5) | 990 | 276 | 220 | 22.2% |
| test | 2025-07-01 … 2025-10-01 (4) | 947 | 325 | 211 | 22.3% |

| Test (same 947 rows) | PR-AUC | ROC-AUC | Brier | Precision | Recall | F1 | TP / FP / FN |
|---|---:|---:|---:|---:|---:|---:|---|
| Rule policy (medium ⇒ flag) | 0.320 | 0.674 | 0.346 | 0.360 | 0.711 | 0.478 | 150 / 267 / 61 |
| Rule-margin heuristic | 0.450 | 0.748 | 0.258 | 0.479 | 0.493 | 0.486 | 104 / 113 / 107 |
| Majority class | 0.223 | 0.500 | 0.173 | n/a | 0.000 | 0.000 | 0 / 0 / 211 |
| **Logistic regression** (selected) | **0.702** | **0.869** | **0.112** | 0.568 | 0.673 | 0.616 | 142 / 108 / 69 |
| Random forest | 0.576 | 0.845 | 0.130 | 0.469 | 0.792 | 0.589 | 167 / 189 / 44 |

**Comparison on test:** a seller-clustered bootstrap (1,000 resamples) of the PR-AUC difference.

| Comparison | Difference | 95% CI |
|---|---:|---|
| Logistic regression − rule policy | +0.38 | [+0.32, +0.44] |
| Logistic regression − rule-margin heuristic | +0.25 | [+0.18, +0.32] |
| Logistic regression − random forest | +0.13 | [+0.08, +0.17] |

**Thresholds and calibration:**
- **Decision threshold:** 0.3375, chosen on validation.
- **Top 10% of test rows:** precision 0.85 at recall 0.38.
- **Calibrated ECE:** 0.035, against 0.171 uncalibrated.

**Top signals:**
- **Permutation importance on test:** `fault_return_rate`, `avg_handling_hours`, `avg_rating`,
  `late_handling_rate`, `fault_cancel_rate`.
- **Interpretation:** these are recent-window versions of the policy's own components (an
  association, not causation).

**Reproducibility:**
- Retraining with the same feature set, config and seed reproduces the run id and model versions.
- Every prediction is bit-identical (max difference 0.0) for both models, after setting the forest
  to `n_jobs=1`.

**Why the task is this predictable:** the tier at T+1 month is evaluated on lines ordered in
[T − 89 d, T − 1 d). Those lines exist at T, but their later returns and reviews do not yet. The
model therefore partly anticipates the policy's own 30-day maturity lag. That is legitimate (only
pre-T events are used), but it is a large part of the measured skill.
