# MGIP demonstration plan (5–10 minute walkthrough)

> Every figure below is from the **synthetic** FULL dataset (`full_s42_c`). Say so at the start:
> "This is generated data for a portfolio project; it describes no real company."

All values were produced and verified on 2026-11-24 with the commands shown. Nothing needs an API
key: the AI analyst runs in **guided (offline) mode** on the same verified pipeline.

## Before the interview (5 minutes)

```powershell
cd C:\Users\shria\Desktop\buisness
docker compose up -d                       # PostgreSQL (localhost only)
.\.venv\Scripts\Activate.ps1
mgip healthcheck                           # expect: healthcheck PASSED
mgip app                                   # http://127.0.0.1:8501 (leave it open)
```

Keep a second PowerShell window open in the same folder for steps 6 and 7.

## Walkthrough

| Time | Step | Show | Say |
|---|---|---|---|
| 0:00 | **1. The problem** | README top section | A multi-seller marketplace needs trustworthy KPIs, customer and seller insight, and a way to ask questions without wrong numbers. Every component is built so that numbers are reproducible and verifiable. |
| 0:45 | **2. Executive Overview** | 8 KPI cards for 2025 vs 2024 | GMV **$12,268,555.04** (+62.1%), NMV **$10,485,917.74**, platform net revenue **$1,120,511.99**, take rate **10.69%** (-0.07 pp), orders **50,820**, AOV **$230.49**, session conversion **4.94%**, on-time delivery **88.0%**. Point out that the take-rate arrow is red because a falling take rate is bad, and that rates change in percentage points. The trends tab separates GMV/NMV from net revenue (one axis per chart). |
| 2:00 | **3. KPI Explorer** | search `sla`, then `aov` | The 17 KPIs come from one approved catalog: formula, numerator, denominator, NULL handling. For AOV, open **Not supported (and why)**: order-level KPIs are never split by seller. Run the `total` query: full-history GMV is **$23,200,264.58**, the same value Power BI reconciles. |
| 3:15 | **4. AI analyst: evidence-backed answer** | Guided question: *Where did it change?*, On-Time Delivery Rate, by carrier, 2025 vs 2024 | Answer: **+0.3 pp** (87.8% → 88.0%), with each carrier's contribution split into rate and mix components. Open **Evidence** (exact decimal values and their source templates) and **Verification** (every number is checked; the model may only use evidence placeholders). Say "accounted for", never "caused". |
| 4:45 | **5. Seller and operations pages** | Seller Performance & Risk, then Operations | The rule-based defect rate is **8.25%** at the 2026-01-01 snapshot, with tiers shown as text labels. ML risk is a separate, clearly labelled estimate, and its missing panel says why (no approved template yet). Operations: cancellation **4.89%**, with reason contributions that add up to the rate. |
| 6:00 | **6. Refusal and clarification** | `python scripts/demo_offline.py` | *"What was revenue last year?"* gets a **clarification**: 'revenue' can mean GMV, NMV or platform net revenue. *"Which sellers have the highest AOV?"* is **refused** with the catalog's reason. Neither reaches the database. |
| 7:00 | **7. Power BI reconciliation** | `python powerbi\build\reconcile.py` | **17/17 match**: the Power BI measures equal the SQL KPI views. Optionally open `powerbi\MGIP.pbip` in Power BI Desktop. |
| 8:00 | **8. Engineering** | `docs/ARCHITECTURE.md` dependency map | Separate database roles; the AI reads only an allowlist through a validated read-only executor; 59 approved templates; exact-decimal analysis; verifier with deterministic fallback; JSONL audit. A tested end-to-end chain runs from the data generator to the Streamlit answer. |
| 9:00 | **9. Honest limits** | README, Limitations | Synthetic data; no live LLM evaluation yet; some analytics wait for approved templates; local single-user demo. |

## Short version (about 5–7 minutes)

| Time | Step | Show |
|---|---|---|
| 0:00 | Problem and approach | README top: trustworthy numbers, synthetic data |
| 0:45 | Executive Overview | 2025 vs 2024 cards: GMV $12,268,555.04 (+62.1%); rates change in pp; a falling take rate is red |
| 1:45 | KPI Explorer | `aov` → "Not supported (and why)": order-level KPIs are never split by seller |
| 2:30 | AI analyst (guided) | "Where did it change?" On-time delivery by carrier, 2025 vs 2024; open Evidence and Verification; say "accounted for", never "caused" |
| 3:45 | Refusal and clarification | `python scripts\demo_offline.py`: "revenue" asks which KPI; seller AOV is refused; neither reaches the database |
| 4:45 | Power BI reconciliation | `python powerbi\build\reconcile.py`: 17/17 match |
| 5:30 | Evaluation and limits | [EVALUATION.md](EVALUATION.md) summary: 130/130 advanced-intelligence cases, the 123 original cases identical with the features on and off; then the README limitations |

**Optional: Business Performance Summary.** Before the demo, set `ANALYST_INSIGHTS=true` in `.env`
and restart `mgip app`. Open **Business Performance Summary**, choose 2025-Q3 vs the year earlier
and press **Build summary**: six sections from verified answers, the carrier on-time insight in
Delivery and returns with its diagnosis by carrier and shipping method, and suggested next questions.
A second build is served from the cache. The data stays synthetic.

## Expected script output (step 6)

```
Q: What was GMV in 2025?
   outcome: answered
   Gross Merchandise Value (GMV) for 2025-01-01 to 2025-12-31: $12,268,555.04.
Q: What was revenue last year?
   outcome: clarification
   'revenue' can mean several KPIs: Gross Merchandise Value (GMV) (gmv); Net Merchandise Value (NMV) (nmv); Platform Net Revenue (net_revenue). Which one?
Q: Which sellers have the highest AOV?
   outcome: refused
   This is an order-level KPI. Many orders contain several sellers and categories, ...
Q: Where did on-time delivery change by carrier between 2024 and 2025?
   outcome: answered
   On-Time Delivery Rate (Delivery SLA) changed by +0.3 pp ... (from 87.8% to 88.0%).
```

## If something goes wrong

| Symptom | Fix |
|---|---|
| "The analytics backend is unavailable" | `docker compose up -d`, wait for *healthy*, reload the page |
| Pages show old numbers after a new `mgip transform` | wait 15 minutes (cache expiry) or restart `mgip app` |
| "Ask in plain English" is disabled | expected without a provider key (`ANTHROPIC_API_KEY` or `GEMINI_API_KEY`); use the guided tab |

## Interview talking points

- **Why the LLM never does arithmetic:** numbers come from approved SQL and exact Python decimals; the
  model only words them through placeholders. A verifier rejects invented numbers, unsupported
  dates, wrong comparison directions, causal claims and missing caveats.
- **Why refusals matter:** splitting an order-level KPI by seller double counts multi-seller orders.
  The catalog encodes that, and the analyst refuses rather than guessing.
- **Data honesty:** NULL is never shown as zero, censored cohorts are blank, and small session
  groups are suppressed.
