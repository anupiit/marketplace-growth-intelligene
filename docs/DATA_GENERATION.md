# Synthetic Data Generation (Phase 2)

Everything in this dataset is synthetic. Patterns come from the input assumptions in
[config/data_generation.yaml](../config/data_generation.yaml) and the named constants listed
below. Correlations and model performance measured on it do not demonstrate real-world
behavior (see [ARCHITECTURE §6.3](ARCHITECTURE.md#63-synthetic-data-limitations)).

## Running

```powershell
mgip generate --profile dev  --seed 42                    # ~10k orders, about 1 s plus checks
mgip generate --profile full --seed 42 --run-id my_run    # ~100k orders, about 19 s end to end
mgip generate --help
```

Output goes to `data/raw/<run_id>/` (git-ignored):

| File | Content |
|---|---|
| `<table>.parquet` × 11 | categories, customers, sellers, products, sessions, orders, order_items, payments, shipments, returns, reviews |
| `manifest.json` | run_id, schema_version, generator_version, profile and volumes, seed, config_hash, generated_at, time window and snapshot, row counts, per-file SHA-256, dataset_fingerprint, library versions, timings, peak memory, quality summary |
| `config_snapshot.json` | validated generator config, KPI shared definitions and attribution rules used |
| `generation_report.json` | every data quality check (191) and a descriptive profile of the data |
| `_truth/*.parquet` | latent generator variables (seller quality, customer purchase rate, intended attribution scenario). **For evaluation only. Never load into `core` and never use as model features.** |

The CLI exits with a non-zero code if any quality check fails. The run directory is written
atomically (a temp dir is renamed on success) and is never overwritten without `--overwrite`.

## Reproducibility

- Each entity draws from its own child stream of `numpy.random.SeedSequence(seed)`. The stream list is append-only, so changing one entity never shifts another's random numbers.
- Parquet files are written from explicit Arrow schemas, with no pandas metadata, fixed row groups and zstd compression. Identical data therefore gives byte-identical files.
- `dataset_fingerprint` is the SHA-256 over the 11 table hashes. Same seed + profile + config hash + library versions ⇒ same fingerprint.
- Faker only builds small seeded name pools, and its output can change between Faker versions. The manifest records all library versions.

## Snapshot semantics

The data is a snapshot taken at `end_date + 1 day` (2026-01-01 00:00 UTC). Events that would happen
later are not observed yet. That produces realistic in-flight states (`in_transit`, `label_created`,
`processing`, `pending` payments, returns still in `requested`/`approved`) and exercises the KPI
maturity rules. `promised_delivery_date` may fall after the snapshot (it is a promise, not an event).

## Model per entity

| Entity | Mechanism (all parameters in config unless listed below) |
|---|---|
| Categories | 8 top-level categories, 35 leaf subcategories. Products sit on leaves and commission is inherited from the parent |
| Sellers | Latent quality `q ~ Beta(8, 2)`. Tiers follow quality with noise (gold best). Lognormal size sets demand share. 45% onboard before the window |
| Products | Every seller has ≥ 1 product. Count per seller ∝ size. Lognormal price inside the category range, 60% charm pricing (.99), cost ratio U(0.45, 0.80). Listed after the seller onboards |
| Customers | Signups follow growth × seasonality. 15% never buy. First order = signup + 1 h + Exp(14 d). Active lifetime Exp(540 d), then churn. Purchase rate ~ Gamma(0.8), so counts are negative-binomial. The rate scale is solved to hit `target_orders` |
| Orders | Timestamps follow weekly, monthly and hour-of-day intensity inside each customer's active window. Items = 1 + Poisson(1.4). Extra items come from the first item's seller with p = 0.6, else from the catalog. A product is only ordered after it is listed |
| Pricing | Integer cents throughout. Historical unit price = list price deflated by 3%/yr. Seller markdowns on 15% of lines. Order promos (22% overall, ×1.5 in Nov–Dec, ×1.3 on first orders) are allocated to lines, with the remainder on the largest line. Free shipping above thresholds. 7% tax, rounded half up |
| Sessions | Built from `kpi_definitions.yaml#conversion_attribution`: checkout sessions (converted, 15% anonymous at start, 12% timed out ≤ 20 min before the order), outside-window and customer-mismatch sessions for the 3% unattributed orders, browse and bot traffic. Volumes are derived so conversion = 4%, bots = 3%, anonymous ≈ 35%, bounce ≈ 40% and cart abandonment ≈ 70% |
| Payments | 2% of non-COD first attempts fail. Half retry successfully (a second payment row) and the rest cancel the order (`payment_failed`). Bank transfers settle after a lognormal delay (median 4 h). COD is paid on delivery |
| Shipments | One per (order, seller). Handling time is lognormal with median `16 + 50·(1 − q)²` hours. Transit is gamma plus a carrier-specific exponential delay. 0.3% are lost (declared after 14 days). Promised date = order date + method days |
| Cancellations | Whole-order and always before anything ships. Reason rates match config: `out_of_stock` hazard ∝ (1 − q)², `delivery_too_slow` when nothing has shipped after 1.5 days, plus customer-initiated and payment-failure cancellations |
| Returns | p = 8% × category multiplier × seller factor. Low-quality sellers shift reasons toward seller-fault reasons. Requested within the 30-day return window. Terminal status drawn from config, shown at the stage reached by the snapshot. 10% partial refunds. **Lifecycle (generator 0.2.0, schema 2.1.0)**: authorization-first, with decision (approve/reject) + U(0.5, 3) d, receipt + U(2, 10) d, refund + U(0.5, 3) d (`assumptions.returns.lifecycle`). Only the stages reached by the snapshot get a timestamp. See [RETURN_LIFECYCLE.md](RETURN_LIFECYCLE.md) |
| Reviews | Verified: 22% of delivered lines (more likely after a late delivery or return), up to 60 days after delivery. Ratings come from an ordinal model: latent N(shift, 1) cut at the baseline distribution's quantiles. The shift is lowered by late delivery, returns and low seller quality, then centered so the overall mix follows the baseline. Unverified: 5 per 1,000 lines, `order_item_id` NULL. 60% have text |

### Minor assumptions kept in code (named constants)

| Constant | Value | Module |
|---|---|---|
| `RETRY_SAME_METHOD_SHARE` | 0.6 | fulfillment |
| `HOLIDAY_CODE_SHARE`, `SAVE10_SHARE` | 0.6, 0.5 | orders |
| `SAME_SELLER_GIVE_UP_ATTEMPT` | 25 redraw rounds | orders |
| `OWN_CHANNEL_SHARE` | 0.5 | sessions |
| `BOT_BOUNCE_SHARE`, `BOT_DESKTOP_SHARE`, `BOT_DIRECT_SHARE` | 0.5, 0.8, 0.6 | sessions |
| `FILLER_SENTENCE_SHARE` | 0.3 | aftersales |
| Stage durations (approve, receive, refund) | U(0.5,3), U(2,10), U(0.5,3) days | aftersales |

## Schema additions vs. the Phase 1 table list

- `payments.attempted_ts` (NOT NULL): failed attempts have no `paid_ts`, so the attempt time is needed.
- `sellers.seller_name`: display name.
- `returns.approved_ts`, `rejected_ts`, `refunded_ts`, `lifecycle_version` (schema 2.1.0, Phase 5B). The
  lifecycle delays equal the constants used before 0.2.0 and are drawn in the same order, so for a given
  seed every other column of every table is identical to a 0.1.0 run (verified for `dev_s42` and `full_s42`).
- Status vocabularies produced: payments `succeeded | failed | refunded | pending | cancelled`;
  shipments `label_created | in_transit | delivered | lost`. Order and return statuses come from the KPI catalog.

## Data quality checks (203; 191 before the Phase 5B lifecycle checks)

Run automatically by the CLI. `mgip.generation.quality` contains them, and the unit tests corrupt data to prove the checks catch it.

| Family | Count | Examples |
|---|---|---|
| primary_key | 11 | unique, non-null, dense ids |
| nullability | 81 | every NOT NULL column in the schema contract |
| foreign_key | 23 | all FKs, composite (product, seller) and (order_item, product, seller), one shipment per (order, seller) |
| timestamp | 30 | nothing after the snapshot, signup ≤ order, listed ≤ ordered, shipped ≤ delivered, returns within window, reviews after delivery |
| business | 29 | cent-exact line and order totals, discount allocation, status vocabularies, cancelled ⇒ no shipments, one non-failed payment per order, refund ≤ line total |
| attribution | 8 | bots never convert, the reference attribution **exactly matches the generator's intended scenario for every order**, ~3% unattributed, anonymous and multi-order conversions exist, conversion within 5% of target |
| reviews | 6 | rating 1–5, verified ⇔ order_item, one per line, reviewer = order customer |
| seller_quality | 3 | defect rate vs latent quality (Spearman < −0.3), tier ordering, p90 ≥ 2× p10 |

## Known limitations

- **Seller volume vs. the 90-day risk window.** About 238k lines over 1,200 sellers and 12 quarters averages roughly 16 lines per seller per quarter. In the latest 90-day window only ~40% of sellers reach `min_lines = 20` (180 d: ~57%, 365 d: ~67%). Under the approved rules most sellers will be `insufficient_data` in any one window. This needs a Phase 5 decision.
- **Typical seller is near the medium defect threshold.** With the approved base rates (8% returns, 52% of them seller-fault, 22% review rate), the median full-window seller defect rate is ~6.7% against the 6% medium threshold.
- **Realized order growth (+115% in 2024, +53% in 2025) exceeds `yearly_growth_rate` (25%).** Growth applies to acquisition and purchase intensity, and the customer base accumulates from a launch at `start_date`. This keeps cohorts clean (no left-censoring) but looks like a young marketplace.
- **Same-seller basket share is ~55% vs 60% configured,** because some sellers list only one product.
- **Reviews ≈ 49.5k vs the ~45k estimate in the architecture doc.** The configured 22% rate applies to ~224k delivered lines. The earlier estimate assumed fewer delivered lines.
- **Reading Parquet with plain `pandas.read_parquet`** shows nullable ids as float64 and money as `Decimal` objects. Phase 3 should read with Arrow type mapping. The files themselves carry `int64` and `decimal(12,2)`.
