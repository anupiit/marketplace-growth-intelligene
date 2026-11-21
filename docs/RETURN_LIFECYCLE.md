# Return Lifecycle & Historical Seller Risk (Phase 5B)

> All data is **synthetic**. Lifecycle delays are generator assumptions
> ([config/data_generation.yaml](../config/data_generation.yaml) `assumptions.returns.lifecycle`), not
> observed marketplace behaviour.

## Process (authorization-first, unchanged since Phase 2)

```
requested ──► approved ──► received ──► refunded
     │
     └──────► rejected            (decided without physical receipt)
```

The generator has always decided a return (approve or reject) **before** the item comes back,
and core has always forbidden `received_ts` on a rejected return. Phase 5B keeps that business
process. It records the decision and refund times that were previously computed and discarded.

## States and timestamps (`core.returns`, lifecycle_version = 2)

| `return_status` | meaning | requested_ts | approved_ts | rejected_ts | received_ts | refunded_ts | refund_amount |
|---|---|:-:|:-:|:-:|:-:|:-:|:-:|
| `requested` | awaiting decision (pending) | ✓ | – | – | – | – | – |
| `approved` | authorised, awaiting the item | ✓ | ✓ | – | – | – | – |
| `rejected` | terminal; no receipt, no refund | ✓ | – | ✓ | – | – | – |
| `received` | item back, refund pending | ✓ | ✓ | – | ✓ | – | – |
| `refunded` | terminal | ✓ | ✓ | – | ✓ | ✓ | ✓ |

**Chronology:**
- requested ≤ approved ≤ received ≤ refunded, and requested ≤ rejected.
- Approval and rejection are mutually exclusive.
- A refund requires approval and receipt.
- The database enforces all of this (`sql/ddl/004`): `ck_returns_lifecycle_state`,
  `ck_returns_lifecycle_chronology`, `ck_returns_decision_exclusive`, plus the 001 CHECKs.
- The generator and validator quality checks enforce the same rules.

**Transitions:**

| From | To | Event timestamp | Delay (config, days) |
|---|---|---|---|
| requested | approved | approved_ts | `request_to_decision` U(0.5, 3) |
| requested | rejected | rejected_ts | `request_to_decision` U(0.5, 3) |
| approved | received | received_ts | `approval_to_receipt` U(2, 10) |
| received | refunded | refunded_ts | `receipt_to_refund` U(0.5, 3) |

**Snapshot censoring:** each return gets a terminal outcome from `statuses`. The status shown is the
latest stage reached by the data-end snapshot, and only those stages' timestamps are written, so no
timestamp lies after the snapshot. Some states can be either final or still in flight at the
snapshot: `approved` (5% of returns never progress) and `received` (6%). The data, like a real
system, cannot tell those apart; both are simply pending at T.

## Pre-existing records (lifecycle_version = 1)

- Rows loaded before migration 004, and rows from schema-2.0.0 runs (`dev_s42_a`, `full_s42_a`), have
  **no recorded approval, rejection or refund time**.
- The migration marks them `lifecycle_version = 1` and leaves `approved_ts`, `rejected_ts` and
  `refunded_ts` **NULL**: unknown, never guessed.
- Nothing is inferred from `return_status`, `received_ts` or `refund_amount`.
- `ck_returns_legacy_undated` keeps it that way.
- The loader upgrades a 2.0.0 run in the same way: verified against its own contract, then given the
  four columns with NULL timestamps and version 1.

## Observability at a historical snapshot T

An event is observable at T only if its timestamp is **strictly before T**.

| Seller-risk component | Event used | Rule at T |
|---|---|---|
| (a) attributed out-of-stock cancellation | `cancelled_ts` | `< T` (unchanged) |
| (b) late handling | handling deadline / `shipped_ts` / `cancelled_ts` | unchanged (COD vs prepaid clock) |
| **(c) seller-fault return** | `requested_ts`, `rejected_ts` | requested `< T` **and not** rejected `< T` |
| (d) negative verified review | `review_ts` | `< T` (unchanged) |

For component (c):
- **Pending requests count.** A request that is pending, approved, received or refunded at T is a
  non-rejected request, which is the catalog definition of a seller-fault return.
- **Rejections count only from when they are dated.** A rejection decided at or after T is unknown
  at T, so the request still counts there. It drops out from the first snapshot after the rejection.
- **Receipt, approval and refund times never affect (c).** They are tested anyway.
- **Legacy rows** (rejection undated) keep the Phase 4 rule exactly. They count as not rejected at
  every historical snapshot, and their final status is used only at the data-end snapshot, where it
  is observed.
- **At the data-end snapshot both rules equal the final-status rule.** Every dated rejection is
  before the snapshot, so the `seller_defect_rate` KPI is unchanged on identical data.

**Not changed** (approved definitions):
- the 90-day window;
- the 20-line minimum;
- thresholds and tier precedence;
- the multi-seller out-of-stock attribution rule;
- the COD/prepaid handling clock;
- all KPI formulas;
- the data-end scorecard `agg_seller_monthly` (documented as not point-in-time).

## Verification

| What | Where |
|---|---|
| Generator: states, chronology, delays, censoring, determinism, legacy-config equivalence | `tests/unit/generation/test_return_lifecycle.py` |
| Quality checks detect lifecycle corruption | same file, `test_quality_detects_lifecycle_corruption` |
| Historical invariance (all future events changed), future rejection, future refund, future request, pending return | `tests/integration/test_mart_point_in_time.py` |
| Legacy rows: Phase 4 rule, invariance, parity | `tests/integration/test_return_lifecycle_db.py` |
| Migration: clean DB, down → up with row/key preservation, rollback refusal, DB rejects invalid rows | same file |
| Every `seller_risk_rule_tiers` column vs the Python reference | `tests/integration/risk_helpers.py` (small run, dataset) |
| Independent SQL recount of (c) | `sql/quality/mart/24_return_lifecycle_observability.sql` |

## Results (seed 42; SYNTHETIC)

| Run | Returns | requested / approved / rejected / received / refunded | Pre-existing columns vs 0.1.0 run |
|---|---:|---|---|
| `dev_s42_c` | 1,733 | 66 / 116 / 109 / 112 / 1,330 | identical (all 11 tables) |
| `full_s42_c` | 17,727 | 754 / 1,145 / 1,253 / 1,091 / 13,484 | identical (all 11 tables) |

Seller risk on FULL, before (Phase 5A, `full_s42_a`) vs after (`full_s42_c`):

| | Before | After |
|---|---:|---:|
| Seller-fault lines removed (rejected before the snapshot) | – | 1,701 on 1,354 historical rows |
| Rows with more defects | – | 0 |
| Data-end snapshot rows changed | – | 0 (KPI `seller_defect_rate` 0.082516 unchanged) |
| Historical tiers high / medium / low / insufficient | 2,742 / 2,470 / 3,367 / 20,216 | 2,646 / 2,484 / 3,449 / 20,216 |
| Tier changes | – | 176 (all one or two levels down; 111 sellers, 30 snapshots) |
| Pooled historical defect rate (classified rows) | 0.08854 | 0.08581 |

All 17 KPIs and every Phase 4 and 5A mart table are byte-identical between the two runs.

## Known limitations

- **Reviews and returns.** Review ratings and text are generated from the line's *final*
  non-rejected return. A review dated before the return request can therefore reflect that return.
  This is generator causality, not mart leakage: the review is observable at `review_ts`. Changing it
  would change reviews and the `seller_defect_rate` KPI, so it is left as is and documented.
- **Phase 5A value.** Customer value at T stays merchandise before refunds, an approved 5A definition.
  `refunded_ts` would now allow a dated refund adjustment, but that needs a separate decision.
- **Legacy rows are less precise historically.** They still count later-rejected requests at
  historical snapshots. Only regenerated data (schema 2.1.0) is exact.
- **One delay shape.** Delays are uniform, as before. The config validates
  `distribution: uniform` only.
