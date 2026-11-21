# Customer Analytics Report (Phase 5A)

> **SYNTHETIC DATA: patterns reflect generator assumptions, not a real business.** Run `full_s42_a`, data-end snapshot 2026-01-01 00:00:00+00:00. Customer lifetimes and
> purchase rates are generated from documented assumptions (config/data_generation.yaml), so the retention
> and churn patterns below describe the synthetic dataset. They are not evidence about real customers.

Generated 2026-11-21T13:07:47+00:00 by `mgip analyze customers`. All values are computed from the mart.

## Definitions (config/customer_analytics.yaml)

- Purchase occasion: orders sharing a validated attributed checkout session (same customer) form one occasion.
- As-of features use only orders placed and not cancelled before T. Value = merchandise before refunds (refunds are undated).
- Inactivity horizon H = 180 days. observed_churned = recency > H and tenure >= H (reversible). immature = tenure < H.
- Recency bands [35, 90, 180, 365] days; frequency thresholds [2, 3, 5, 8] occasions; monetary = tie-aware quintiles within each as-of population.

## Segments at 2026-01-01

| Segment | Buyers | Share | Merchandise share | Avg recency (d) | Avg occasions |
|---|---:|---:|---:|---:|---:|
| champions | 2,754 | 9.7% | 32.3% | 29 | 10.6 |
| loyal | 3,100 | 10.9% | 16.4% | 79 | 4.8 |
| potential_loyalist | 1,008 | 3.5% | 2.3% | 45 | 2.0 |
| new | 3,669 | 12.9% | 5.4% | 34 | 1.3 |
| needs_attention | 2,361 | 8.3% | 3.4% | 134 | 1.3 |
| at_risk | 1,758 | 6.2% | 11.4% | 266 | 6.2 |
| lost | 13,800 | 48.5% | 28.9% | 554 | 2.0 |

![segments](segments.png)

## Value by segment (data-end: approved NMV and platform net revenue kept separate)

| Segment | Customers | NMV | NMV share | Platform net revenue | Repeat share of NMV | AOV (merchandise) |
|---|---:|---:|---:|---:|---:|---:|
| champions | 2,754 | 6,372,777.41 | 32.3% | 683,505.61 | 91.0% | 228.07 |
| loyal | 3,100 | 3,236,736.43 | 16.4% | 346,452.11 | 79.5% | 227.01 |
| potential_loyalist | 1,008 | 451,531.37 | 2.3% | 48,460.68 | 53.2% | 238.15 |
| new | 3,669 | 1,079,951.34 | 5.5% | 115,242.37 | 25.2% | 231.06 |
| needs_attention | 2,361 | 674,985.23 | 3.4% | 71,973.92 | 23.8% | 225.09 |
| at_risk | 1,758 | 2,234,977.34 | 11.3% | 240,121.67 | 84.1% | 216.15 |
| lost | 13,800 | 5,666,658.83 | 28.7% | 610,103.87 | 51.0% | 213.78 |

Value concentration: the top 10% of customers by NMV hold 44.8%; the top 20% hold 64.1%. 183 buyers have NMV <= 0 (fully refunded). Their M score still reflects merchandise before refunds, because refunds are undated and M must stay point-in-time. Only a merchandise value <= 0 forces m = 1.

![value deciles](value_deciles.png)

## Retention

- Approved KPIs: 90-day repeat purchase rate 36.7%; month-1 cohort retention 16.8%; 12-month customer NMV 627.71.
- Gap between consecutive occasions (observed) p25 / p50 / p75 / p90: [13.5, 36.0, 84.9, 164.9] days.
- Kaplan-Meier median time to next purchase: 66.8 days. P(no repurchase within 180 d) = 30.7%, within 365 d = 23.5%.

| Occasion rank | Eligible occasions | Repeat within 90 d |
|---:|---:|---:|
| 1 | 24,781 | 35.5% |
| 2 | 13,391 | 48.9% |
| 3 | 8,796 | 56.4% |
| 4 | 6,278 | 63.0% |
| 5 | 4,724 | 66.7% |
| 6 | 3,593 | 70.8% |
| 7 | 2,810 | 72.9% |
| 8 | 2,246 | 74.8% |
| 9 | 1,776 | 81.2% |
| 10+ | 9,098 | 85.7% |

![time to next purchase](time_to_next_purchase.png)

![new vs returning](new_vs_returning.png)

## Churn (observed state vs forward outcome; no prediction model)

- At 2026-01-01: 6,225 active, 15,558 observed_churned, 6,667 immature, 6,550 registered but never purchased. Observed churned share (active + churned only): 71.4%.
- Latest mature outcome window (T = 2025-07-01): forward churn 49.8% of 10,022 active/immature buyers; reactivation 9.4% of 11,653 churned buyers. Churn is reversible.
- Forward labels for as-of dates later than snapshot - 180 days are NULL (immature), never 0.

![churn](churn.png)

## Behaviour (data-end)

- Basket: 2.99 items, 2.39 lines and 1.64 sellers per order (customer average).
- Median purchase rate: 0.15 occasions per 30 days (customers with >= 90 d tenure).
- Registered-session conversion: 5.3%. This is a lower bound, because anonymous browsing can only be linked at checkout.

| Top category | Share of customers (primary category) | Share of merchandise |
|---|---:|---:|
| electronics | 30.1% | 37.9% |
| sports_outdoors | 22.7% | 23.3% |
| fashion | 15.2% | 12.1% |
| home_kitchen | 12.2% | 11.9% |
| toys_games | 8.3% | 6.9% |
| beauty | 4.3% | 3.2% |
| books_media | 4.1% | 2.9% |
| grocery | 3.0% | 1.9% |

## Limitations

- Synthetic data: retention, churn and value patterns come from generator assumptions (exponential lifetimes, Gamma purchase rates).
- Refunds and return decisions are undated, so historical value is merchandise before refunds. The data-end view uses approved NMV.
- The three-year window starts at the marketplace launch, so early cohorts have more observable history than recent ones.
- Phase 5A builds labels only: no churn or CLV prediction model was trained.
