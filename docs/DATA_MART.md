# Data Mart, KPIs & Quality (Phase 4)

```powershell
mgip load --run-id full_s42_a      # Phase 3: core (needs a passing `mgip validate`)
mgip transform                     # rebuild mart in ONE transaction, 16 mart assertions before COMMIT
mgip quality                       # 9 core + 17 mart assertions, read-only, exit 1 on any failure
pytest -m integration              # mart tests on POSTGRES_TEST_DB (micro fixture + small run)
pytest -m dataset                  # parity of the main DB's mart with the Python reference
```

## Build

`mgip transform` (src/mgip/pipeline/transform.py) runs in a single transaction with `TimeZone = UTC`:

1. `sql/marts/00_kpi_params.sql` creates `mart.kpi_params` and `mart.seller_risk_thresholds`. Python fills
   them from `config/kpi_definitions.yaml` (shared definitions, attribution), `config/seller_risk_rules.yaml`
   and the loaded run's manifest (`snapshot_ts` = the KPI "data end"). **No rule, window or threshold is
   hardcoded in SQL.**
2. `sql/marts/NN_*.sql` (dims → facts → aggregates), then `sql/kpis/NN_*.sql` (views), in name order.
   Every table has an explicit DDL and column list. Foreign keys are added after each bulk insert, so
   they're validated in one set-based pass (6× faster than per-row triggers; integrity is unchanged).
3. `ANALYZE`, then all 17 `sql/quality/mart` assertions. Any failure rolls back the whole rebuild and the
   previous mart stays live (PostgreSQL DDL is transactional). `ops.pipeline_runs` records `failed`.

## Seller-risk ML tables (Phase 5C)

`44_ml_params`, `45_ml_seller_features` and `46_ml_seller_labels` build point-in-time model features
and forward outcome labels for every `seller_risk_rule_tiers` row. The registry tables
(`ml_feature_sets`, `ml_training_runs`, `ml_model_versions`, `ml_evaluation_metrics`, `ml_predictions`)
are created by `sql/ddl/005_ml_registry.sql`, written only by `mgip ml`, and never dropped by the
transform. See [SELLER_RISK_ML.md](SELLER_RISK_ML.md). Approved KPI objects are unchanged.

## Star schema and grains

| Object | Grain (PK) | Notes |
|---|---|---|
| `dim_date` | day (`date_key`) | gap-free from the earliest seller onboarding to max(promise date, snapshot). Weekday, ISO week, month, US retail holidays, `is_in_observation_window` |
| `dim_customer` | customer | cohort = month of first **non-cancelled** order, first-order attributes, 90-day / 12-month eligibility flags (`has_repeat_within_90d` NULL when censored) |
| `dim_seller` | seller | tier, primary category, product counts |
| `dim_product` | product | category hierarchy flattened (leaf + top), current commission rate |
| `fct_order_items` | order line | **atomic money fact**: gross, line total, COGS, commission snapshot, refunds, NMV, net revenue, maturity flags, the 4 seller-defect components with point-in-time timestamps |
| `fct_orders` | order | money **rolled up from lines** (never re-joined), attribution reason + attributed session |
| `fct_sessions` | session | eligibility, attributed order count, converted (once), resolved customer |
| `fct_shipments` | shipment (= order × seller, UNIQUE) | due / on-time / late, handling hours, delivery days (exact NUMERIC) |
| `fct_returns` | return | completed / rejected / seller-fault flags, days to return |
| `fct_reviews` | review | verified flag, negative flag (verified only), days after delivery |
| `agg_customer_cohorts` | cohort_month × months_since_first_order | full triangle. Cells not fully observed have NULL measures |
| `agg_seller_monthly` | seller × month | numerators + denominators for every rate. Defect rate NULL below min volume or inside the return window |
| `seller_risk_rule_tiers` | seller × monthly snapshot | **rule-based** tier (not ML), point-in-time trailing window, `insufficient_data` per policy |
| `agg_daily_kpis` | day | additive components, each on its KPI's period date. Daily ratios are for convenience only |

**Fanout control.** Returns and reviews are pre-aggregated to one row per line before joining. The
shipment join is 1:1 by the core UNIQUE (order, seller). Order money is a roll-up of its lines.
Assertions 01, 04, 05, 09 and 15 prove row parity with core and money reconciliation. The tests show that
a naive `orders × lines × shipments` join inflates money while the mart doesn't.

**Exactness.** Money is NUMERIC(…,2). Net revenue is NUMERIC(20,6) unrounded (NMV × rate). Derived
rates and durations are unconstrained NUMERIC, so stored values compare exactly against thresholds.

## KPI implementation (all 17, `config/kpi_definitions.yaml`)

| Area | KPI | View (period) |
|---|---|---|
| Value | gmv, nmv, net_revenue, take_rate, order_count, aov | `v_kpi_value_monthly` (order month) |
| Funnel | session_conversion_rate, cart_abandonment_rate | `v_kpi_funnel_monthly` (session-start month), `v_attribution_coverage_monthly` |
| Customers | repeat_purchase_rate_90d | `v_kpi_repeat_purchase_90d` (cohort) |
| | cohort_retention_rate | `v_kpi_cohort_retention` |
| | customer_nmv_12m | `v_kpi_customer_nmv_12m` (cohort) |
| Profitability | gross_margin_rate | `v_kpi_gross_margin_monthly` (order month) |
| Operations | cancellation_rate, return_rate | `v_kpi_cancellation_monthly`, `v_kpi_return_rate_monthly` (order month) |
| | on_time_delivery_rate | `v_kpi_on_time_delivery_monthly` (promised month) |
| | avg_delivery_days (+ median, p90) | `v_kpi_delivery_days_monthly` (delivered month) |
| | seller_defect_rate | `v_kpi_seller_defect_rate` (seller × trailing window) |
| all | one row per KPI, whole dataset | `v_kpi_summary` |

### Business definitions (audited after Phase 4; seller_defect_rate edge cases updated in the KPI catalog)

- **Data end** = the run's `snapshot_ts`. "At least 90 days / 12 months before the data end" means the
  first order is ≤ snapshot − 90 days / − 12 months.
- **(a) Out-of-stock cancellation**: the reason is recorded per order. It's charged to a seller **only when
  evidence identifies the seller**, which means a single-seller order. On multi-seller orders it's kept as
  an unattributed seller-fault cancellation: it counts in the platform cancellation rate,
  `fct_orders.fault_cancellation_attribution = 'unattributed_multi_seller'`, and
  `agg_seller_monthly.unattributed_fault_cancel_lines`. It is never charged to any seller. No
  allocation is invented.
- **(b) Late handling**: the 2-day clock starts when the order becomes shippable: `order_ts` for
  cash on delivery, payment capture for prepaid methods. An order never paid (payment failed, or
  pending bank transfer) carries no handling obligation. A line is late if it shipped after the
  deadline, or hadn't shipped by the deadline while the order was still open. Orders cancelled before
  the deadline are never late. Each seller in a multi-seller order is judged on its own shipment.
- **(c) Seller-fault returns, point-in-time** (revised in Phase 5B, see
  [RETURN_LIFECYCLE.md](RETURN_LIFECYCLE.md)): a seller-fault request counts at snapshot S if it was
  requested before S and **not rejected before S**. Since core-2.1.0 a rejection is dated
  (`rejected_ts`, `lifecycle_version = 2`), so a request rejected after S still counts at S and drops
  out from the first snapshot after its rejection. Receipt, approval and refund times don't affect (c).
  Legacy rows (`lifecycle_version = 1`, rejection undated) keep the Phase 4 rule: a request counts
  whatever its final status at historical snapshots, and the final status is used only at the data-end
  snapshot, where it is observed.
- **(d) Negative verified review**: counts at S when review_ts < S.
- **Commission**: one static rate per category for the whole dataset (config and core have no rate history),
  so the line snapshot equals the category rate. A slowly changing dimension isn't needed.
- **Summary scope**: `cohort_retention_rate` = month 1, pooled over fully observed cohorts.
  `seller_defect_rate` = pooled (Σ defects / Σ lines) over sellers whose KPI is defined (≥ min lines) in the
  trailing window at the data-end snapshot. Every ratio in `v_kpi_summary` is a pooled numerator/denominator,
  never an average of rates.
- `agg_seller_monthly` is an as-of-data-end scorecard. Only `seller_risk_rule_tiers` is point-in-time.

### Audit changes and impact (FULL)

| Metric | Before audit | After |
|---|---|---|
| Lines charged an out-of-stock defect | 2,367 (incl. 1,489 on multi-seller orders) | 878 (single-seller only); 1,489 unattributed |
| Late-handling lines | 5,851 | 5,433 (bank-transfer lines late only because of the customer's payment delay removed) |
| Pooled seller defect rate at data end | 0.0905 (3,064 / 33,875, all sellers) | 0.0825 (2,388 / 28,940, sellers with ≥ 20 lines) |
| Tiers at data end (high / medium / low / insufficient) | 158 / 154 / 171 / 717 | 144 / 142 / 197 / 717 |
| Historical risk rows hiding an undated rejection | 1,356 of 27,595 (look-ahead) | 0. These rows now count 1,703 more requests |
| All other KPIs | – | unchanged (GMV, NMV, take rate, conversion, retention, return, on-time…) |

`tests/integration/test_mart_point_in_time.py` mutates only future information (flips every return to
rejected, deletes later reviews and returns, delays later shipments). Historical rows stay identical
while the data-end row changes. With the old rule the same test fails (defect_lines differ in 16.6% of
historical rows).

## Reconciliation evidence

- `mgip.analytics.kpi_reference`: an independent pandas implementation on `core` (integer cents,
  exact fractions). **All 17 KPIs match** on the micro fixture, the generated small run, DEV and FULL. Money
  diff = 0.00, ratios ≤ 1e-20, avg delivery days ≤ 1e-8.
- **Attribution**: every order's reason and every session's eligibility, conversion, order count and
  resolved customer are identical to `mgip.analytics.attribution` (2,441,031 sessions on FULL).
- **Micro fixture** (`tests/integration/test_mart_micro.py`): 17 KPI values computed by hand, plus line
  flags, attribution rows, the cohort triangle, seller month and risk tier, and fanout.

## Measured performance (FULL, Windows + Docker Desktop, PostgreSQL 16)

| Step | Time |
|---|---|
| `mgip transform` (whole transaction) | 33.9 s (35.5 s wall); `31_fct_orders_sessions` ≈ 15 s (2.44M sessions, one scan) |
| mart assertions inside transform | 5.3 s |
| `mgip quality` (25 assertions) | 4.5–6.0 s (8.4 s wall) |
| `pytest -m dataset` (reference parity on FULL) | 62 s |
| DEV transform / quality | 9.9 s / 0.7 s |

Before the FK change, the FULL transform took 198 s.

## Limitations

- The full rebuild only works on a full reload. There are no incremental mart updates.
- 717 of 1,200 sellers are `insufficient_data` at the final snapshot (90-day window, ≥ 20 lines), as
  predicted in Phase 2. The policy is unchanged and needs a decision before Phase 5.
- Return lifecycle timestamps exist only for schema-2.1.0 data (Phase 5B). Legacy rows
  (`lifecycle_version = 1`) still count a later-rejected request at historical snapshots, because their
  rejection time was never recorded and is not guessed.
- Holiday flags use simple rules (no observed-day shifting). The time zone is UTC only.
- The transform drops and recreates only the objects its own files define. Renamed objects need a manual drop.
