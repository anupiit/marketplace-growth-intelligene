# Customer Analytics Report (Phase 5A)

> **SYNTHETIC DATA: patterns reflect generator assumptions, not a real business.** Run `dev_s42_c`, data-end snapshot 2026-01-01 00:00:00+00:00. Customer lifetimes and
> purchase rates are generated from documented assumptions (config/data_generation.yaml), so the retention
> and churn patterns below describe the synthetic dataset. They are not evidence about real customers.

Generated 2026-11-21T17:27:00+00:00 by `mgip analyze customers`. All values are computed from the mart.

## Definitions (config/customer_analytics.yaml)

- Purchase occasion: orders sharing a validated attributed checkout session (same customer) form one occasion.
- As-of features use only orders placed and not cancelled before T. Value = merchandise before refunds (refunds are undated).
- Inactivity horizon H = 180 days. observed_churned = recency > H and tenure >= H (reversible). immature = tenure < H.
- Recency bands [35, 90, 180, 365] days; frequency thresholds [2, 3, 5, 8] occasions; monetary = tie-aware quintiles within each as-of population.

## Segments at 2026-01-01

| Segment | Buyers | Share | Merchandise share | Avg recency (d) | Avg occasions |
|---|---:|---:|---:|---:|---:|
| champions | 273 | 8.3% | 28.4% | 31 | 9.8 |
| loyal | 310 | 9.4% | 15.5% | 82 | 4.7 |
| potential_loyalist | 120 | 3.7% | 2.1% | 41 | 2.0 |
| new | 428 | 13.0% | 5.2% | 34 | 1.2 |
| needs_attention | 305 | 9.3% | 4.2% | 136 | 1.3 |
| at_risk | 175 | 5.3% | 10.7% | 265 | 5.5 |
| lost | 1,674 | 51.0% | 33.8% | 546 | 1.8 |

![segments](segments.png)

## Value by segment (data-end: approved NMV and platform net revenue kept separate)

| Segment | Customers | NMV | NMV share | Platform net revenue | Repeat share of NMV | AOV (merchandise) |
|---|---:|---:|---:|---:|---:|---:|
| champions | 273 | 647,717.20 | 28.3% | 64,931.80 | 90.6% | 253.94 |
| loyal | 310 | 356,639.85 | 15.6% | 35,622.53 | 79.9% | 251.98 |
| potential_loyalist | 120 | 47,402.20 | 2.1% | 4,816.72 | 45.5% | 211.55 |
| new | 428 | 121,067.17 | 5.3% | 12,274.22 | 20.9% | 234.26 |
| needs_attention | 305 | 97,503.48 | 4.3% | 9,738.19 | 24.9% | 255.97 |
| at_risk | 175 | 245,510.11 | 10.7% | 24,510.77 | 81.6% | 265.87 |
| lost | 1,674 | 773,458.65 | 33.8% | 76,719.55 | 46.5% | 262.33 |

Value concentration: the top 10% of customers by NMV hold 44.7%; the top 20% hold 64.9%. 22 buyers have NMV <= 0 (fully refunded). Their M score still reflects merchandise before refunds, because refunds are undated and M must stay point-in-time. Only a merchandise value <= 0 forces m = 1.

![value deciles](value_deciles.png)

## Retention

- Approved KPIs: 90-day repeat purchase rate 32.4%; month-1 cohort retention 14.3%; 12-month customer NMV 678.81.
- Gap between consecutive occasions (observed) p25 / p50 / p75 / p90: [15.9, 42.9, 94.5, 186.1] days.
- Kaplan-Meier median time to next purchase: 86.4 days. P(no repurchase within 180 d) = 36.2%, within 365 d = 27.8%.

| Occasion rank | Eligible occasions | Repeat within 90 d |
|---:|---:|---:|
| 1 | 2,857 | 31.1% |
| 2 | 1,413 | 47.1% |
| 3 | 901 | 53.7% |
| 4 | 630 | 59.7% |
| 5 | 461 | 63.8% |
| 6 | 338 | 66.0% |
| 7 | 258 | 71.3% |
| 8 | 187 | 75.9% |
| 9 | 152 | 74.3% |
| 10+ | 645 | 83.9% |

![time to next purchase](time_to_next_purchase.png)

![new vs returning](new_vs_returning.png)

## Churn (observed state vs forward outcome; no prediction model)

- At 2026-01-01: 662 active, 1,849 observed_churned, 774 immature, 715 registered but never purchased. Observed churned share (active + churned only): 73.6%.
- Latest mature outcome window (T = 2025-07-01): forward churn 53.0% of 1,119 active/immature buyers; reactivation 9.0% of 1,378 churned buyers. Churn is reversible.
- Forward labels for as-of dates later than snapshot - 180 days are NULL (immature), never 0.

![churn](churn.png)

## Behaviour (data-end)

- Basket: 2.99 items, 2.41 lines and 1.59 sellers per order (customer average).
- Median purchase rate: 0.14 occasions per 30 days (customers with >= 90 d tenure).
- Registered-session conversion: 5.3%. This is a lower bound, because anonymous browsing can only be linked at checkout.

| Top category | Share of customers (primary category) | Share of merchandise |
|---|---:|---:|
| electronics | 42.0% | 54.6% |
| home_kitchen | 15.0% | 13.2% |
| sports_outdoors | 15.0% | 13.7% |
| fashion | 10.1% | 7.6% |
| beauty | 5.7% | 3.7% |
| toys_games | 5.5% | 3.8% |
| books_media | 3.6% | 1.8% |
| grocery | 3.2% | 1.4% |

## Limitations

- Synthetic data: retention, churn and value patterns come from generator assumptions (exponential lifetimes, Gamma purchase rates).
- Refunds and return decisions are undated, so historical value is merchandise before refunds. The data-end view uses approved NMV.
- The three-year window starts at the marketplace launch, so early cohorts have more observable history than recent ones.
- Phase 5A builds labels only: no churn or CLV prediction model was trained.
