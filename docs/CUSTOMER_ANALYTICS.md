# Customer analytics

```powershell
mgip transform                 # builds the customer objects inside the single mart transaction
mgip quality                   # 9 core + 27 mart assertions (6 customer assertions)
mgip analyze customers         # reports/customer/customer_report.md + PNG charts (SYNTHETIC)
pytest -m integration          # incl. customer parity, leakage, micro hand-computed tests
pytest -m dataset              # main-DB parity with the independent Python reference
```

> All findings describe **synthetic data**. Customer lifetimes (exponential, mean 540 d) and purchase
> rates (Gamma) are generator assumptions, so retention and churn patterns reflect them, not real customers.

Configuration: [config/customer_analytics.yaml](../config/customer_analytics.yaml), loaded at transform time into
`mart.customer_params` and `mart.customer_segment_rules`. No threshold is hardcoded in SQL.

## Objects

| Object | Grain | Notes |
|---|---|---|
| `bridge_order_occasion` | order (all statuses) | original order ids preserved. Grouped only with evidence: same customer **and** same validated attributed session. Unattributed orders are never merged. `occasion_id` = smallest order id of the group |
| `fct_purchase_occasions` | occasion with ≥ 1 non-cancelled order | `order_ids` array, merchandise, approved NMV, net revenue (separate), sequence |
| `fct_purchase_intervals` | occasion | gap to the next occasion. The last occasion is right-censored at the snapshot |
| `agg_customer_asof` | customer × monthly as-of date T | **point-in-time** RFM, scores, segment, churn state, category preference |
| `customer_churn_labels` | customer × T | **forward outcomes only**, kept apart from features. NULL when immature |
| `agg_customer_activity_monthly` | month | active / new / returning / reactivated / newly churned, NMV split |
| `agg_customer_profile` | buyer (data-end) | historical CLV (NMV), net revenue, AOV, basket, gaps, categories, sessions |
| views | – | `v_customer_segment_summary`, `v_customer_state_summary`, `v_customer_churn_outcomes`, `v_customer_value_contribution`, `v_customer_value_by_segment`, `v_repeat_by_occasion_rank`, `v_customer_category_affinity`, `v_customer_rfm_current` |

## Exact definitions

- **Whole days** = floor((T − ts) / 1 day). T = 00:00 UTC on the first of each month, from the window start + 1 month
  through the data-end snapshot (36 dates on FULL).
- **Counted order at T**: `order_ts < T` and not cancelled before T (`cancelled_ts IS NULL OR cancelled_ts >= T`).
- **Frequency** = number of distinct occasions of counted orders. **Recency / tenure** = days since the last /
  first occasion (an occasion starts at its earliest counted order).
- **Historical value at T** = SUM(merchandise_net) of counted orders: line totals after discounts, **before
  refunds**. Refunds were undated in core when this definition was approved. `refunded_ts` now exists (see the return lifecycle in [DATA_PLATFORM.md](DATA_PLATFORM.md#return-and-cancellation-lifecycle)), but the approved definition is unchanged.
  End-of-data value uses the approved **NMV**. Platform **net revenue** is reported separately.
- **Scores**: R = 5 − #{edges in [35, 90, 180, 365] that recency exceeds}. F = 1 + #{edges in [2, 3, 5, 8] ≤ occasions}.
  M = 1 if value ≤ 0, else 1 + ⌊5 · (rank_min − 1) / n_positive⌋ over T's buyers with positive value
  (rank_min = ascending rank, ties share the lowest, so equal values always get equal scores).
- **Segments** (first match wins; a brute-force coverage proof is in the tests): new (tenure ≤ 89) → lost
  (recency ≥ 366) → lost (recency ≥ 181, F ≤ 2) → at_risk (recency ≥ 181, F ≥ 3) → champions (R, F, M ≥ 4) →
  loyal (R ≥ 3, F ≥ 3) → potential_loyalist (R ≥ 4, F ≤ 2) → needs_attention (all remaining).
- **Churn state at T** (H = 180): immature if tenure < H; active if recency ≤ H; else **observed_churned**.
  This is reversible: a churned buyer who purchases again is counted as reactivated.
- **Forward labels**: window [T, T + H). An order counts if placed in the window and not cancelled before T + H.
  `churned_within_h` applies to active and immature buyers; `reactivated_within_h` applies to churned buyers.
  Both are NULL unless T + H ≤ snapshot. **No model is trained.**
- **Monthly activity** (data-end statuses): new = first occasion in the month; reactivated = an occasion more than H
  days after the previous one; newly churned = the month of last occasion + H + 1 days with no occasion in between.
- **Category preference**: top-level category with the highest merchandise. Ties go to the lowest category id.
  Computed point-in-time in `agg_customer_asof` and at the data end in the profile.

## Leakage controls (tested)

- As-of features are rebuilt from order-level events before T and never read `dim_customer` lifetime fields
  (checked statically). Quintiles are ranked within T's own population. Category preference uses only counted lines.
- `test_future_events_cannot_change_past_customer_snapshots` deletes every order placed on or after a
  mid-history T and rejects every return. All as-of rows up to T are identical (including m_score and
  primary category), while the forward labels change.
- `_truth` files are never read (checked statically).

## Verification

- Independent pandas reference (`mgip.analytics.customer.reference`), built from core plus the attribution and
  KPI references: **0 mismatches** on the small run, DEV and FULL, across every column of the as-of, label,
  occasion, activity and profile tables (money exact to the cent).
- A corruption test proves the parity check detects a changed m_score.
- `test_zero_value_buyer_scores_m1_in_sql` fully discounts one buyer in core and checks the SQL path: value 0,
  m_score 1 at every T, NULL category share, all assertions passing, parity intact. (On the generated data no as-of
  value is <= 0, because refunds are excluded from M; fully refunded buyers keep the M of their gross purchases.)
- Micro fixture with hand-computed RFM, segments, occasions, intervals, labels, profile and activity.
