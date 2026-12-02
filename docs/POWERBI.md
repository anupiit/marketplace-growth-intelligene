# Power BI marketplace intelligence dashboard

> **SYNTHETIC DATA.** Every page shows a disclaimer. Numbers describe the generated marketplace, not a
> real business. ML probabilities are risk estimates on synthetic data, not guarantees.

## What exists, and what was verified

| Item | Status |
|---|---|
| `powerbi/MGIP.pbip`: semantic model (`model.bim`, TMSL) + report (PBIR) + theme | **Generated** by `powerbi/build/build_pbip.py` |
| All 193 report and model JSON files | **Validated against the official Microsoft schemas** (`fetch_schemas.py`); the validator was shown to reject deliberately broken files |
| Model structure | **Checked**: columns, sort-by columns, relationships, every DAX table/column/measure reference, every visual field |
| Sources | **Verified as `mgip_bi`**: every object and column readable; 15 relationships with unique keys and 0 orphans |
| KPI logic | **17/17 approved KPIs reconcile exactly** (measure logic re-expressed in SQL over the same imported objects) → [POWERBI_RECONCILIATION.md](POWERBI_RECONCILIATION.md) |
| Opening in Power BI Desktop, DAX compilation, refresh, rendering, screenshots | **NOT done**: this environment cannot operate the Power BI Desktop GUI. Steps below. |

## Open and refresh (Windows, Power BI Desktop 2.159+ with PBIR enabled)

1. Run `mgip transform`. It builds the presentation views `mart.bi_*` and the ML views, and must have run
   after the latest `mgip ml train`.
2. If needed, enable **File → Options → Preview features → Power BI Project (.pbip)** and
   **Store reports using enhanced metadata format (PBIR)**.
3. Open `powerbi/MGIP.pbip`.
4. Credentials prompt (PostgreSQL, `localhost:5433`, database `marketplace`):
   - Use **Database** authentication with user **`mgip_bi`** and the `MGIP_BI_PASSWORD` value from `.env`.
   - Power BI stores the credentials in your local credential cache, **never** in the project files.
   - `.pbi/localSettings.json` and `.pbi/cache.abf` are git-ignored.
5. Encryption: the local Docker PostgreSQL has no TLS. When asked, connect **unencrypted**, or untick
   *Encrypt connections* in *Data source settings*. Use a TLS-enabled server for anything beyond local use.
6. **Refresh.** Import mode loads 789,559 rows from 23 mart objects. Full source extraction as `mgip_bi`
   takes 4.7 s on this machine; Power BI's own processing time has to be measured in Desktop.
7. Open the **KPI Check** page. All 17 rows must read `match`.
8. Check the filtered scenarios in [POWERBI_RECONCILIATION.md](POWERBI_RECONCILIATION.md) §B.

**Changing server or database:** use *Transform data → Edit parameters* (`PgServer`, `PgDatabase`).

**Regenerating the project after a spec change:**
```
python powerbi/build/fetch_schemas.py
python powerbi/build/build_pbip.py
python powerbi/build/verify_sources.py
python powerbi/build/reconcile.py
```
`tests/unit/test_powerbi_build.py` fails if the committed project differs from the generator output.

## Data model

Full generated reference: [POWERBI_MODEL.md](POWERBI_MODEL.md), covering every table, column,
relationship (with a Mermaid diagram), measure, page and visual with its mart source.

**Model shape:**
- **Star model.** Dimensions `Date` (marked date table), `Seller` and `Product` filter the facts
  `OrderLines`, `Orders`, `Shipments`, `Returns`, `Sessions` (daily aggregate) and `CustomerActivity`.
  Risk tables relate to `Seller`.
- **Relationships:** all many-to-one and single-direction. There are no many-to-many and no
  bidirectional filters.
- **Product is not related to Seller.** That would create an ambiguous path to the facts; sellers
  reach products through order lines.
- **One active date relationship per fact**, on its approved period date:
  - order lines and orders: order date;
  - shipments: promised date for on-time delivery;
  - returns: request date;
  - sessions: session date.
- **Delivery time** uses an inactive delivered-date relationship (`USERELATIONSHIP`).
- **Snapshot and as-of tables are not related to Date:** customer segments, observed states, forward
  outcomes, cohorts and risk history. Their pages have their own as-of slicers, and the visuals say
  "as of" / "not date-filtered".
- **Technical keys are hidden.** Seller and product labels include the id, because names are not unique.

**Imported objects** (mart only; never `core`, `ops` or `_truth`):
- **Facts and dimensions:** `dim_date`, `dim_seller` (without `seller_tier`), `dim_product`,
  `fct_order_items`, `fct_orders`, `fct_shipments`, `fct_returns`.
- **New presentation views:** `bi_sessions_daily`, `bi_seller_risk_latest`, `bi_ml_predictions`,
  `bi_ml_model_current`. These are aggregations and joins only, with no new definitions
  (`sql/bi/`, reconciled by mart assertion 25).
- **Approved customer and KPI views:** `v_customer_*`, `v_kpi_cohort_retention`,
  `v_kpi_repeat_purchase_90d`, `v_kpi_customer_nmv_12m`, `v_repeat_by_occasion_rank`.
- **Snapshot tables:** `agg_customer_activity_monthly`, `agg_customer_profile`,
  `seller_risk_rule_tiers`, `v_kpi_summary`.

## Measures (92, explicit only)

- **Implicit measures are disabled** (`discourageImplicitMeasures`). Measures are organized in folders:
  1 Value · 2 Funnel · 3 Customers · 4 Sellers & Risk · 5 Products · 6 Operations ·
  8 Reconciliation · 9 Labels.
- **KPI measures reproduce the approved formulas** as pooled numerator/denominator ratios, never as
  averages of rates.
- **Presentation-only measures say so in their description:**
  - Avg Selling Price;
  - Discount Rate;
  - Cancelled Line Share;
  - Repeat Buyers;
  - NMV Share of Total;
  - the data-end scorecard shares.
- **Formats:** currency `$#,0`; rates `0.0%` / `0.00%`.
- **No timestamp conversion in Power Query.** PostgreSQL `TIMESTAMPTZ` reaches Power Query as a zone-less
  `datetime` (older connectors shift it to local time), so `DateTimeZone.*` fails and `Date.From` can shift
  evening-UTC dates. Every imported date is a PostgreSQL `DATE`: the customer purchase dates are computed
  in `mart.bi_customer_profile` as `(ts AT TIME ZONE 'UTC')::date`, the mart's UTC convention.
  Tests enforce it.

**Filter rules (decided 2026-11-22):**
- **Session Conversion and Cart Abandonment** return **BLANK** under a category, product or seller
  filter, because sessions carry no product, category or seller. The card subtitle explains why.
- **On-time Delivery and Avg Delivery Days** are **BLANK** under a category/product filter, because a
  shipment can span categories. They do filter by seller.
- **ML probabilities are never shown stale:** `bi_seller_risk_latest` shows a stored probability only when
  the selected model was trained on the **currently loaded dataset run** and the seller is **still**
  low/medium at the snapshot. Otherwise the status reads "not scored: model trained on another dataset
  run" or "prediction withdrawn: tier changed since scoring". Mart assertion 25 enforces this. After a
  new data load, run `mgip ml train` to restore scores.
- **Under a category or seller filter, `Orders` and `AOV`** describe orders containing such lines. AOV
  is then the average category (or seller) merchandise per such order.

## Pages

| Page | Content | Slicers |
|---|---|---|
| Executive Overview | 8 KPI cards; GMV vs NMV, net revenue and order trends; NMV by category; segment contribution (as-of); rule-tier distribution (data end) | Date, Category, Seller |
| Funnel & Traffic | sessions → eligible → cart → converted; trends (month → week → day drill); conversion by channel, landing page and device; attribution | Date, Channel, Device, Visitor type |
| Customer Intelligence | buyers, repeat, NMV, approved repeat/12m KPIs, top-10%/20% concentration; RFM segments; cohort heatmap (censored cells blank); **observed** states vs **forward** outcome labels (separate visuals); new vs returning (data-end restated); top customers → drill-through | Segment as-of, State as-of, Activity month |
| Seller Performance & Risk | sellers, sufficient/insufficient, high tier, pooled defect rate (approved KPI); rule tiers and tiers over time; **ML estimates** (probability bands; "not scored" for high/insufficient sellers); ranking → drill-through; pooled rule metrics | Rule tier, ML status, Seller category |
| Product & Pricing | GMV/NMV/net revenue, units, ASP, discount, return and margin KPIs; category value, trend and discount; product ranking | Date, Category, Seller |
| Operations & Fulfillment | on-time, delivery days, late handling (data-end), cancellation, return KPIs; return lifecycle status (requests ≠ refunds); defect trends; on-time by carrier; delivery by seller | Date, Seller, Carrier |
| KPI Check | the 17 approved KPIs: PostgreSQL value vs Power BI measure, difference, status | none |
| Seller detail (drill-through) | rule tier, probability as text, prediction snapshot, model version, model input values, rule metrics, risk over time | from a seller |
| Customer detail (drill-through) | segment, observed churn state, NMV, profile metrics | from a customer |

**Design:**
- **Light theme:** surface `#fcfcfb`, white cards with hairline borders, Segoe UI.
- **Palette:** the validated categorical palette (blue, orange, aqua, yellow, …), checked with the
  dataviz validator. Aqua and yellow are below 3:1 contrast, so every chart has a legend and the
  numbers are also available as tables.
- **Heatmap:** a sequential blue ramp for cohort retention.
- **Charts:** no dual-axis charts.
- **Layout:** 16 px grid; navigation buttons on every page; footer disclaimer on every page.

## Manual validation checklist (to run in Power BI Desktop)

- [ ] The project opens without errors, and every measure compiles (Model view shows no ⚠).
- [ ] Refresh succeeds. Record the duration (*Optimize → Performance analyzer* / refresh dialog) and
      the model size (*File → Info*, or the `.pbi/cache.abf` size).
- [ ] KPI Check: 17/17 `match`.
- [ ] Executive cards match [POWERBI_RECONCILIATION.md](POWERBI_RECONCILIATION.md) §B for all 4 scenarios.
- [ ] A Category or Seller filter blanks Session Conversion (and Category blanks On-time), and the
      subtitle explains why.
- [ ] Date slicer: trend charts follow it; the as-of / data-end visuals don't, as labelled.
- [ ] Seller drill-through from the Seller ranking shows tier, probability (or "not scored"), snapshot
      and model version.
- [ ] Customer drill-through from Top customers shows the profile.
- [ ] Cohort heatmap: not-yet-observed cells are blank (not 0%).
- [ ] Screenshots of the 6 main pages, saved to `reports/powerbi/`.

## Known limitations

- **Not opened, refreshed or screenshotted by the implementer.** Report formatting objects are not
  covered by the schemas (they are free-form), so cosmetic settings may need adjusting in Desktop.
- **Category traffic is impossible:** sessions have no product or category, so landing-page type is
  shown instead.
- **Seller detail shows model inputs, not per-seller contributions.** Contributions are not persisted
  by the seller-risk ML pipeline, and adding them would change its approved outputs.
- **Customer, segment, state and outcome visuals are as-of or data-end outputs.** Monthly activity is
  restated with final order statuses.
- **The defect and late-handling shares on Operations are the data-end scorecard.** The point-in-time
  view is on the risk page.
- **Fixed Decimal (4 dp) and Double storage** cause sub-cent differences. Reconciliation uses a 1e-6
  relative tolerance.
- **Import mode:** data changes only on refresh, after `mgip transform`.
