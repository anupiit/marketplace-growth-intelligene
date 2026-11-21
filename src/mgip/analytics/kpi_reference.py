"""Independent pandas reference implementation of the 17 KPIs, cohort retention and
rule-based seller risk tiers. It reads only ``core`` tables plus the KPI catalog and risk rules
(never the mart).

Its only purpose is to reconcile the SQL mart: the integration tests require exact agreement.
Money is computed in integer minor units (cents; net revenue in 1e-6 dollars) and ratios as exact
fractions, so differences can't hide in floating point. Delivery days are the one float
measure; they are compared to the mart's 6-decimal values with a tolerance.
"""

from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal
from fractions import Fraction
from typing import Any

import numpy as np
import pandas as pd
from sqlalchemy import Engine

from mgip.analytics import attribution as attr
from mgip.analytics.kpi_catalog import KpiCatalog
from mgip.generation.schema import CURRENT_LIFECYCLE_VERSION

CORE_COLUMNS: dict[str, str] = {
    "orders": (
        "order_id, customer_id, session_id, order_ts, order_status, cancelled_ts, "
        "cancellation_reason"
    ),
    "order_items": (
        "order_item_id, order_id, product_id, seller_id, quantity, unit_price, "
        "unit_cost_snapshot, line_total"
    ),
    "products": "product_id, seller_id, category_id",
    "categories": "category_id, commission_rate",
    "sessions": (
        "session_id, customer_id, session_start_ts, session_end_ts, is_bot_traffic, added_to_cart"
    ),
    "shipments": (
        "shipment_id, order_id, seller_id, shipped_ts, promised_delivery_date, delivered_ts"
    ),
    "returns": (
        "return_id, order_item_id, requested_ts, return_reason, return_status, refund_amount, "
        "rejected_ts, lifecycle_version"
    ),
    "reviews": "review_id, order_item_id, seller_id, rating, review_ts",
    "sellers": "seller_id, onboarded_ts",
    "payments": "order_id, payment_method, payment_status, paid_ts",
}


@dataclass(frozen=True)
class RefParams:
    snapshot_ts: pd.Timestamp
    window_start: pd.Timestamp
    catalog: KpiCatalog
    risk: dict[str, Any]

    @property
    def snapshot_date(self) -> pd.Timestamp:
        return self.snapshot_ts.normalize()


@dataclass(frozen=True)
class KpiValue:
    numerator: Any
    denominator: Any
    value: Any  # Fraction, int, Decimal, float or None


def load_core(engine: Engine) -> dict[str, pd.DataFrame]:
    frames = {}
    with engine.connect() as conn:
        conn.exec_driver_sql("SET TimeZone = 'UTC'")
        for table, cols in CORE_COLUMNS.items():
            # coerce_float=False keeps NUMERIC as exact Decimal (pandas would otherwise use float)
            frames[table] = pd.read_sql(
                f"SELECT {cols} FROM core.{table}",  # noqa: S608  (fixed identifiers above)
                conn,
                coerce_float=False,
            )
    for name in ("orders", "sessions", "returns", "reviews"):
        df = frames[name]
        for c in df.columns:
            if c.endswith("_ts"):
                df[c] = pd.to_datetime(df[c], utc=True)
    for c in ("shipped_ts", "delivered_ts"):
        frames["shipments"][c] = pd.to_datetime(frames["shipments"][c], utc=True)
    frames["sellers"]["onboarded_ts"] = pd.to_datetime(frames["sellers"]["onboarded_ts"], utc=True)
    frames["payments"]["paid_ts"] = pd.to_datetime(frames["payments"]["paid_ts"], utc=True)
    frames["shipments"]["promised_delivery_date"] = pd.to_datetime(
        frames["shipments"]["promised_delivery_date"]
    )
    for name in ("orders", "sessions"):
        for c in ("session_id", "customer_id"):
            if c in frames[name]:
                frames[name][c] = frames[name][c].astype("Int64")
    frames["reviews"]["order_item_id"] = frames["reviews"]["order_item_id"].astype("Int64")
    return frames


def _cents(values: pd.Series) -> np.ndarray:
    """Exact Decimal -> integer cents. Floats are rejected (they would silently truncate cents)."""
    out = []
    for v in values:
        if v is None or (not isinstance(v, Decimal) and pd.isna(v)):
            out.append(0)
            continue
        if not isinstance(v, Decimal):
            raise TypeError(f"money must be Decimal, got {type(v).__name__}")
        scaled = v * 100
        if scaled != scaled.to_integral_value():
            raise ValueError(f"money value {v} has more than 2 decimals")
        out.append(int(scaled))
    return np.asarray(out, dtype=np.int64)


def _dollars(cents: int) -> Decimal:
    return Decimal(int(cents)) / 100


def _as_int(value: Any) -> int:
    return int(value)


def _worse(value: Fraction, threshold: Fraction, direction: str) -> bool:
    return value >= threshold if direction == "higher_is_worse" else value <= threshold


def _ratio(num: int, den: int) -> Fraction | None:
    return None if den == 0 else Fraction(num, den)


def line_facts(core: dict[str, pd.DataFrame], p: RefParams) -> pd.DataFrame:
    """One row per order line with every flag the KPIs need (built independently of the mart)."""
    sd = p.catalog.shared_definitions
    o, i = core["orders"], core["order_items"].copy()
    i["gross_c"] = i["quantity"].astype(np.int64) * _cents(i["unit_price"])
    i["line_c"] = _cents(i["line_total"])
    i["cogs_c"] = i["quantity"].astype(np.int64) * _cents(i["unit_cost_snapshot"])
    rates = core["products"].merge(core["categories"], on="category_id")[
        ["product_id", "commission_rate"]
    ]
    rates["rate_bp"] = [int(v * 10000) for v in rates["commission_rate"]]  # Decimal(5,4) -> exact
    i = i.merge(rates[["product_id", "rate_bp"]], on="product_id")
    i = i.merge(
        o[
            [
                "order_id",
                "customer_id",
                "order_ts",
                "order_status",
                "cancelled_ts",
                "cancellation_reason",
            ]
        ],
        on="order_id",
    )
    i["cancelled"] = i["order_status"] == "cancelled"
    sh = core["shipments"][["order_id", "seller_id", "shipped_ts", "delivered_ts"]]
    i = i.merge(sh, on=["order_id", "seller_id"], how="left", validate="many_to_one")

    r = core["returns"].copy()
    r["refund_c"] = _cents(r["refund_amount"])
    r["completed"] = r["return_status"].isin(sd.completed_return_statuses)
    r["request"] = r["return_status"] != "rejected"
    r["fault"] = r["request"] & r["return_reason"].isin(sd.seller_fault_return_reasons)
    agg = r.groupby("order_item_id").agg(
        refund_c=("refund_c", lambda s: int(s[r.loc[s.index, "completed"]].sum())),
        has_request=("request", "any"),
        has_completed=("completed", "any"),
    )
    fault_ts = (
        r[r["fault"]].groupby("order_item_id")["requested_ts"].min().rename("fault_return_ts")
    )
    any_fault = r["return_reason"].isin(sd.seller_fault_return_reasons)
    fault_req_ts = (  # first seller-fault request of ANY final status (rejections are undated)
        r[any_fault].groupby("order_item_id")["requested_ts"].min().rename("fault_request_ts")
    )
    i = i.merge(agg, left_on="order_item_id", right_index=True, how="left")
    i = i.merge(fault_ts, left_on="order_item_id", right_index=True, how="left")
    i = i.merge(fault_req_ts, left_on="order_item_id", right_index=True, how="left")
    i["refund_c"] = i["refund_c"].fillna(0).astype(np.int64)
    i["has_request"] = i["has_request"].fillna(False).astype(bool)
    i["has_completed"] = i["has_completed"].fillna(False).astype(bool)

    rv = core["reviews"].dropna(subset=["order_item_id"])
    neg = (
        rv[rv["rating"] <= sd.negative_review_max_rating]
        .groupby("order_item_id")["review_ts"]
        .min()
    )
    i = i.merge(neg.rename("negative_ts"), left_on="order_item_id", right_index=True, how="left")

    i["nmv_c"] = np.where(i["cancelled"], 0, i["line_c"] - i["refund_c"])
    i["netrev_u"] = i["nmv_c"] * i["rate_bp"]  # units of 1e-6 dollars
    i["kept"] = ~i["cancelled"] & ~i["has_completed"]
    i["mature"] = i["delivered_ts"].notna() & (
        i["delivered_ts"] <= p.snapshot_ts - pd.Timedelta(days=sd.return_window_days)
    )
    # Handling clock: order_ts for cash on delivery, payment capture otherwise, none if never paid
    pay = core["payments"][core["payments"]["payment_status"] != "failed"]
    pay = pay.set_index("order_id")
    method = i["order_id"].map(pay["payment_method"])
    paid = i["order_id"].map(pay["paid_ts"])
    start = paid.where(method != "cash_on_delivery", i["order_ts"])
    i["deadline"] = start + pd.Timedelta(days=sd.seller_handling_sla_days)
    open_until = i["cancelled_ts"].fillna(p.snapshot_ts)
    shipped_late = i["shipped_ts"].notna() & (i["shipped_ts"] > i["deadline"])
    unshipped_late = i["shipped_ts"].isna() & (i["deadline"] <= open_until)
    i["late"] = i["deadline"].notna() & (shipped_late | unshipped_late)
    # Out-of-stock: charged to a seller only when the order has a single seller (evidence)
    sellers_per_order = i.groupby("order_id")["seller_id"].nunique()
    i["order_seller_count"] = i["order_id"].map(sellers_per_order)
    fault_cancel = i["cancelled"] & i["cancellation_reason"].isin(
        sd.seller_fault_cancellation_reasons
    )
    i["f_cancel"] = fault_cancel & (i["order_seller_count"] == 1)
    i["f_cancel_unattributed"] = fault_cancel & (i["order_seller_count"] > 1)
    return i


def compute_kpis(  # noqa: PLR0915  (one linear block per KPI mirrors the catalog order)
    core: dict[str, pd.DataFrame], p: RefParams
) -> dict[str, KpiValue]:
    li = line_facts(core, p)
    o = core["orders"]
    out: dict[str, KpiValue] = {}
    cents = _dollars

    gmv, nmv, netrev = int(li["gross_c"].sum()), int(li["nmv_c"].sum()), int(li["netrev_u"].sum())
    out["gmv"] = KpiValue(cents(gmv), None, cents(gmv))
    out["nmv"] = KpiValue(cents(nmv), None, cents(nmv))
    out["net_revenue"] = KpiValue(Decimal(netrev) / 10**6, None, Decimal(netrev) / 10**6)
    out["take_rate"] = KpiValue(None, None, None if nmv == 0 else Fraction(netrev, nmv * 10**4))
    out["order_count"] = KpiValue(len(o), None, len(o))
    nc = o["order_status"] != "cancelled"
    merch = int(li.loc[~li["cancelled"], "line_c"].sum())
    out["aov"] = KpiValue(
        cents(merch), int(nc.sum()), None if nc.sum() == 0 else Fraction(merch, 100 * int(nc.sum()))
    )

    rules = p.catalog.conversion_attribution
    sessions = core["sessions"]
    conv = attr.session_conversions(sessions, attr.attribute_orders(sessions, o, rules), rules)
    el, cv = int(conv["is_eligible"].sum()), int(conv["is_converted"].sum())
    out["session_conversion_rate"] = KpiValue(cv, el, _ratio(cv, el))
    cart = conv["is_eligible"].to_numpy() & sessions["added_to_cart"].to_numpy()
    ab = int((cart & ~conv["is_converted"].to_numpy()).sum())
    out["cart_abandonment_rate"] = KpiValue(ab, int(cart.sum()), _ratio(ab, int(cart.sum())))

    nco = o[nc].sort_values(["customer_id", "order_ts", "order_id"])
    nco = nco.assign(rn=nco.groupby("customer_id").cumcount())
    first = nco[nco["rn"] == 0].set_index("customer_id")["order_ts"]
    second = nco[nco["rn"] == 1].set_index("customer_id")["order_ts"]
    elig = first[first <= p.snapshot_ts - pd.Timedelta(days=90)]
    second_by_customer: dict[Any, pd.Timestamp] = second.to_dict()
    rep = len(
        [
            c
            for c, t in elig.items()
            if c in second_by_customer and second_by_customer[c] <= t + pd.Timedelta(days=90)
        ]
    )
    out["repeat_purchase_rate_90d"] = KpiValue(rep, len(elig), _ratio(rep, len(elig)))

    coh = compute_cohorts(core, p)
    m1 = coh[(coh["months_since_first_order"] == 1) & coh["is_fully_observed"]]
    a, s = int(m1["active_customers"].sum()), int(m1["cohort_size"].sum())
    out["cohort_retention_rate"] = KpiValue(a, s, _ratio(a, s))

    elig12 = first[first <= p.snapshot_ts - pd.DateOffset(months=12)]
    order_nmv = li.groupby("order_id")["nmv_c"].sum()
    tot12 = 0
    if len(elig12):  # no eligible customer -> NULL KPI (not 0)
        oo = o[o["customer_id"].isin(elig12.index)].copy()
        oo["limit"] = pd.to_datetime(oo["customer_id"].map(elig12), utc=True) + pd.DateOffset(
            months=12
        )
        tot12 = int(order_nmv.reindex(oo.loc[oo["order_ts"] < oo["limit"], "order_id"]).sum())
    out["customer_nmv_12m"] = KpiValue(
        cents(tot12), len(elig12), None if len(elig12) == 0 else Fraction(tot12, 100 * len(elig12))
    )

    k = li[li["kept"]]
    margin, kept = int((k["line_c"] - k["cogs_c"]).sum()), int(k["line_c"].sum())
    out["gross_margin_rate"] = KpiValue(cents(margin), cents(kept), _ratio(margin, kept))
    canc = int((~nc).sum())
    out["cancellation_rate"] = KpiValue(canc, len(o), _ratio(canc, len(o)))
    mat = li[li["mature"]]
    out["return_rate"] = KpiValue(
        int(mat["has_request"].sum()), len(mat), _ratio(int(mat["has_request"].sum()), len(mat))
    )

    sh = core["shipments"].merge(o[["order_id", "order_ts"]], on="order_id")
    delivered = sh["delivered_ts"].notna()
    d_date = sh["delivered_ts"].dt.tz_convert("UTC").dt.tz_localize(None).dt.normalize()
    due = delivered | (sh["promised_delivery_date"] < p.snapshot_date.tz_localize(None))
    on_time = delivered & (d_date <= sh["promised_delivery_date"])
    out["on_time_delivery_rate"] = KpiValue(
        int(on_time.sum()), int(due.sum()), _ratio(int(on_time.sum()), int(due.sum()))
    )
    days = (
        sh.loc[delivered, "delivered_ts"] - sh.loc[delivered, "order_ts"]
    ).dt.total_seconds() / 86400
    out["avg_delivery_days"] = KpiValue(
        float(days.sum()),
        int(delivered.sum()),
        None if delivered.sum() == 0 else float(days.mean()),
    )

    tiers = compute_risk_tiers(core, p, li)
    at = tiers[
        (tiers["snapshot_date"] == p.snapshot_date.tz_localize(None))
        & (tiers["risk_tier"] != "insufficient_data")
    ]
    d, n = int(at["defect_lines"].sum()), int(at["lines"].sum())
    out["seller_defect_rate"] = KpiValue(d, n, _ratio(d, n))
    return out


def compute_cohorts(core: dict[str, pd.DataFrame], p: RefParams) -> pd.DataFrame:
    o = core["orders"]
    nco = o[o["order_status"] != "cancelled"].copy()
    nco["month"] = nco["order_ts"].dt.tz_convert("UTC").dt.tz_localize(None).dt.to_period("M")
    first = nco.sort_values(["order_ts", "order_id"]).groupby("customer_id")["month"].first()
    sizes = first.value_counts()
    last = p.snapshot_ts.tz_convert("UTC").tz_localize(None).to_period("M")
    max_n = (last - sizes.index.min()).n
    active = (
        nco.assign(cohort=nco["customer_id"].map(first))
        .groupby(["cohort", "month"])["customer_id"]
        .nunique()
    )
    rows = []
    snap = p.snapshot_ts.tz_convert("UTC").tz_localize(None)
    for cohort_key, size in sizes.sort_index().items():
        cohort = pd.Period(str(cohort_key), freq="M")
        for n in range(max_n + 1):
            month = cohort + n
            observed = (month + 1).to_timestamp() <= snap
            a = int(active.get((cohort, month), 0))
            rows.append(
                {
                    "cohort_month": cohort.to_timestamp().date(),
                    "months_since_first_order": n,
                    "cohort_size": int(size),
                    "is_fully_observed": observed,
                    "active_customers": a if observed else None,
                    "retention_rate": Fraction(a, int(size)) if observed else None,
                }
            )
    return pd.DataFrame(rows)


def observable_fault_return_lines(
    core: dict[str, pd.DataFrame], p: RefParams, s: pd.Timestamp
) -> set[int]:
    """Order lines with a seller-fault return that is observable as not rejected before ``s``.

    Requested before s, and not rejected before s. Full-lifecycle rows (lifecycle_version 2) are
    judged on rejected_ts. Legacy rows (version 1, rejection undated) count as not rejected at every
    historical snapshot, and their final status is used only at the data-end snapshot.
    """
    sd = p.catalog.shared_definitions
    r = core["returns"]
    r = r[r["return_reason"].isin(sd.seller_fault_return_reasons) & (r["requested_ts"] < s)]
    full = r["lifecycle_version"] == CURRENT_LIFECYCLE_VERSION
    rejected_before = r["rejected_ts"].notna() & (r["rejected_ts"] < s)
    legacy_ok = (s < p.snapshot_date) | (r["return_status"] != "rejected")
    keep = np.where(full, ~rejected_before, legacy_ok)
    return {int(x) for x in r.loc[keep, "order_item_id"]}


def compute_risk_tiers(
    core: dict[str, pd.DataFrame], p: RefParams, lines: pd.DataFrame | None = None
) -> pd.DataFrame:
    li = lines if lines is not None else line_facts(core, p)
    sd, risk = p.catalog.shared_definitions, p.risk
    ret, win = pd.Timedelta(days=sd.return_window_days), pd.Timedelta(days=int(risk["window_days"]))
    ws = p.window_start.tz_localize("UTC") if p.window_start.tzinfo is None else p.window_start
    first_snap = (
        ((ws + ret + win).tz_localize(None).to_period("M") + 1).to_timestamp().tz_localize("UTC")
    )
    snaps = pd.date_range(first_snap, p.snapshot_date, freq="MS")
    rv = core["reviews"].dropna(subset=["order_item_id"])[["order_item_id", "rating", "review_ts"]]
    sellers = core["sellers"]
    rows = []
    for s in snaps:
        lo, hi = s - ret - win, s - ret
        w = li[(li["order_ts"] >= lo) & (li["order_ts"] < hi)]
        # AS-OF: only events observable before the snapshot s
        f_cancel = w["f_cancel"] & (w["cancelled_ts"] < s)
        f_late = (
            w["deadline"].notna()
            & (w["deadline"] < s)
            & ~(w["shipped_ts"].notna() & (w["shipped_ts"] <= w["deadline"]))
            & ~(w["cancelled_ts"].notna() & (w["cancelled_ts"] < w["deadline"]))
        )
        f_return = w["order_item_id"].isin(observable_fault_return_lines(core, p, s))
        f_review = w["negative_ts"].notna() & (w["negative_ts"] < s)
        flags = pd.DataFrame(
            {
                "seller_id": w["seller_id"],
                "d": f_cancel | f_late | f_return | f_review,
                "c": f_cancel,
                "l": f_late,
                "r": f_return,
            }
        )
        g = flags.groupby("seller_id").agg(
            lines=("d", "size"),
            defects=("d", "sum"),
            f_cancel=("c", "sum"),
            f_late=("l", "sum"),
            f_return=("r", "sum"),
        )
        wr = rv[(rv["review_ts"] < s)].merge(w[["order_item_id", "seller_id"]], on="order_item_id")
        rating = wr.groupby("seller_id")["rating"].agg(["size", "sum"])
        for seller_id in sellers.loc[
            sellers["onboarded_ts"].dt.tz_convert("UTC").dt.tz_localize(None).dt.normalize()
            < hi.tz_localize(None),
            "seller_id",
        ]:
            lines_n = _as_int(g.at[seller_id, "lines"]) if seller_id in g.index else 0
            vals = {
                k: _as_int(g.at[seller_id, k]) if seller_id in g.index else 0
                for k in ("defects", "f_cancel", "f_late", "f_return")
            }
            enough = lines_n >= int(risk["min_lines"])
            n_rev = _as_int(rating.at[seller_id, "size"]) if seller_id in rating.index else 0
            metrics = {
                "seller_defect_rate": Fraction(vals["defects"], lines_n) if enough else None,
                "seller_cancellation_rate": Fraction(vals["f_cancel"], lines_n) if enough else None,
                "late_handling_rate": Fraction(vals["f_late"], lines_n) if enough else None,
                "seller_fault_return_rate": Fraction(vals["f_return"], lines_n) if enough else None,
                "avg_verified_rating": (
                    Fraction(_as_int(rating.at[seller_id, "sum"]), n_rev)
                    if enough and n_rev
                    else None
                ),
            }
            high, medium = [], []
            for name, rule in risk["metrics"].items():
                v = metrics[name]
                if v is None:
                    continue
                if _worse(v, Fraction(str(rule["high"])), rule["direction"]):
                    high.append(name)
                if _worse(v, Fraction(str(rule["medium"])), rule["direction"]):
                    medium.append(name)
            tier = (
                "insufficient_data"
                if not enough
                else "high"
                if high
                else "medium"
                if medium
                else "low"
            )
            rows.append(
                {
                    "seller_id": int(seller_id),
                    "snapshot_date": s.tz_localize(None),
                    "window_start": lo.tz_localize(None),
                    "window_end": hi.tz_localize(None),
                    "lines": lines_n,
                    "defect_lines": vals["defects"],
                    "seller_fault_cancel_lines": vals["f_cancel"],
                    "late_handling_lines": vals["f_late"],
                    "seller_fault_return_lines": vals["f_return"],
                    "verified_reviews": n_rev,
                    **metrics,
                    "risk_tier": tier,
                    "breached_high": sorted(high),
                    "breached_medium": sorted(medium),
                }
            )
    return pd.DataFrame(rows)


def to_decimal(value: Any) -> Decimal | None:
    if value is None:
        return None
    if isinstance(value, Fraction):
        return Decimal(value.numerator) / Decimal(value.denominator)
    return Decimal(str(value))
