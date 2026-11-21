"""Post-generation data quality checks and a descriptive profile of the generated data.

The checks are independent of the generator internals. They only read the output tables
(plus the generator's intended attribution scenario, which is compared against the
reference implementation in ``mgip.analytics.attribution``). Metrics describe the synthetic
data. They follow from config assumptions and are not business findings.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import yaml

from mgip.analytics import attribution as attr
from mgip.config.settings import PROJECT_ROOT
from mgip.generation.generator import GeneratedDataset
from mgip.generation.schema import (
    CURRENT_LIFECYCLE_VERSION,
    LEGACY_LIFECYCLE_VERSION,
    PAYMENT_STATUSES,
    SHIPMENT_STATUSES,
    TABLES,
)

# Acceptance tolerances for generated data versus config targets
UNATTRIBUTED_TOLERANCE = 0.01  # absolute, share of orders
CONVERSION_RELATIVE_TOLERANCE = 0.05
MAX_QUALITY_DEFECT_SPEARMAN = -0.3
MIN_DEFECT_SPREAD = 2.0  # p90 / p10 of seller defect rate
MIN_SELLERS_FOR_CORRELATION = 3


@dataclass
class CheckResult:
    name: str
    category: str
    passed: bool
    violations: int
    detail: str = ""


@dataclass
class QualityReport:
    checks: list[CheckResult] = field(default_factory=list)
    metrics: dict[str, Any] = field(default_factory=dict)

    @property
    def passed(self) -> bool:
        return all(c.passed for c in self.checks)

    def failed(self) -> list[CheckResult]:
        return [c for c in self.checks if not c.passed]

    def by_category(self, category: str) -> list[CheckResult]:
        return [c for c in self.checks if c.category == category]

    def to_dict(self) -> dict[str, Any]:
        summary: dict[str, dict[str, int]] = {}
        for c in self.checks:
            s = summary.setdefault(c.category, {"passed": 0, "failed": 0})
            s["passed" if c.passed else "failed"] += 1
        return {
            "passed": self.passed,
            "n_checks": len(self.checks),
            "n_failed": len(self.failed()),
            "summary_by_category": summary,
            "checks": [asdict(c) for c in self.checks],
            "metrics": self.metrics,
        }


def _cents(s: pd.Series) -> np.ndarray:
    """Money -> int64 cents. Exact for Arrow/Decimal input (Phase 3 typed reads, no float
    round-trip) and for the generator's float-dollar frames. NULL becomes 0."""
    arr = pa.array(s, from_pandas=True)
    if pa.types.is_decimal(arr.type):
        cents = pc.cast(pc.multiply(arr, 100), pa.int64())
        exact: np.ndarray = np.asarray(
            pc.fill_null(cents, 0).to_numpy(zero_copy_only=False), dtype=np.int64
        )
        return exact
    values = s.to_numpy(dtype=np.float64, na_value=np.nan)
    rounded: np.ndarray = np.rint(np.nan_to_num(values) * 100).astype(np.int64)
    return rounded


class _Checker:
    def __init__(self, ds: GeneratedDataset) -> None:
        self.ds = ds
        self.t = ds.tables
        self.report = QualityReport()
        self.snapshot = ds.snapshot_ts

    def add(
        self, category: str, name: str, violations: int | float | np.number, detail: str = ""
    ) -> None:
        v = int(violations)
        self.report.checks.append(CheckResult(name, category, v == 0, v, detail))

    # ------------------------------------------------------------------ structural
    def primary_keys(self) -> None:
        for name, schema in TABLES.items():
            col = self.t[name][schema.primary_key]
            self.add(
                "primary_key",
                f"{name}.{schema.primary_key} unique and not null",
                col.duplicated().sum() + col.isna().sum(),
            )

    def nullability(self) -> None:
        for name, schema in TABLES.items():
            df = self.t[name]
            if list(df.columns) != schema.column_names:
                self.add("nullability", f"{name} columns match schema", 1, f"{list(df.columns)}")
                continue
            for c in schema.columns:
                if not c.nullable:
                    self.add("nullability", f"{name}.{c.name} NOT NULL", df[c.name].isna().sum())

    def foreign_keys(self) -> None:
        t = self.t
        fks = [
            ("categories", "parent_category_id", "categories", "category_id"),
            ("sellers", "primary_category_id", "categories", "category_id"),
            ("products", "seller_id", "sellers", "seller_id"),
            ("products", "category_id", "categories", "category_id"),
            ("sessions", "customer_id", "customers", "customer_id"),
            ("orders", "customer_id", "customers", "customer_id"),
            ("orders", "session_id", "sessions", "session_id"),
            ("order_items", "order_id", "orders", "order_id"),
            ("order_items", "product_id", "products", "product_id"),
            ("order_items", "seller_id", "sellers", "seller_id"),
            ("payments", "order_id", "orders", "order_id"),
            ("shipments", "order_id", "orders", "order_id"),
            ("shipments", "seller_id", "sellers", "seller_id"),
            ("returns", "order_item_id", "order_items", "order_item_id"),
            ("reviews", "order_item_id", "order_items", "order_item_id"),
            ("reviews", "customer_id", "customers", "customer_id"),
            ("reviews", "seller_id", "sellers", "seller_id"),
            ("reviews", "product_id", "products", "product_id"),
        ]
        for child, col, parent, pcol in fks:
            values = t[child][col].dropna()
            missing = ~values.isin(t[parent][pcol])
            self.add("foreign_key", f"{child}.{col} -> {parent}.{pcol}", missing.sum())

        products = t["products"].set_index("product_id")["seller_id"]
        items = t["order_items"]
        self.add(
            "foreign_key",
            "order_items.(product_id, seller_id) matches products",
            (items["product_id"].map(products) != items["seller_id"]).sum(),
        )
        rv = t["reviews"]
        self.add(
            "foreign_key",
            "reviews.(product_id, seller_id) -> products",
            (rv["product_id"].map(products) != rv["seller_id"]).sum(),
        )
        verified = rv[rv["order_item_id"].notna()]
        line = items.set_index("order_item_id").loc[verified["order_item_id"].astype("int64")]
        self.add(
            "foreign_key",
            "reviews.(order_item_id, product_id, seller_id) -> order_items",
            (
                (line["product_id"].to_numpy() != verified["product_id"].to_numpy())
                | (line["seller_id"].to_numpy() != verified["seller_id"].to_numpy())
            ).sum(),
        )

        # Shipments: exactly one per (order, seller) pair of non-cancelled orders
        cancelled = t["orders"].set_index("order_id")["order_status"].eq("cancelled")
        pairs = items[["order_id", "seller_id"]].drop_duplicates()
        pairs = pairs[~pairs["order_id"].map(cancelled).to_numpy()]
        ship_pairs = t["shipments"][["order_id", "seller_id"]]
        self.add(
            "foreign_key",
            "shipments unique per (order_id, seller_id)",
            ship_pairs.duplicated().sum(),
        )
        merged = pairs.merge(ship_pairs, how="outer", indicator=True)
        self.add(
            "foreign_key",
            "every non-cancelled (order, seller) pair has a shipment and vice versa",
            (merged["_merge"] != "both").sum(),
        )

    # ------------------------------------------------------------------ time
    def timestamps(self) -> None:
        t = self.t
        snap = self.snapshot
        start = pd.Timestamp(self.ds.config.time_window.start_date, tz="UTC")
        for name, schema in TABLES.items():
            for c in schema.columns:
                if str(c.type).startswith("timestamp"):
                    self.add(
                        "timestamp", f"{name}.{c.name} <= snapshot", (t[name][c.name] > snap).sum()
                    )

        cust_signup = t["customers"].set_index("customer_id")["signup_ts"]
        seller_on = t["sellers"].set_index("seller_id")["onboarded_ts"]
        prod_created = t["products"].set_index("product_id")["created_ts"]
        o = t["orders"]
        order_ts = o.set_index("order_id")["order_ts"]
        p = t["products"]
        self.add(
            "timestamp",
            "products.created_ts >= seller onboarded_ts",
            (p["created_ts"] < p["seller_id"].map(seller_on)).sum(),
        )
        self.add(
            "timestamp",
            "orders.order_ts within [start_date, snapshot)",
            ((o["order_ts"] < start) | (o["order_ts"] >= snap)).sum(),
        )
        self.add(
            "timestamp",
            "orders.order_ts >= customer signup_ts",
            (o["order_ts"] < o["customer_id"].map(cust_signup)).sum(),
        )
        items = t["order_items"]
        line_ts = items["order_id"].map(order_ts)
        self.add(
            "timestamp",
            "ordered product was listed (created_ts <= order_ts)",
            (items["product_id"].map(prod_created) > line_ts).sum(),
        )
        self.add("timestamp", "cancelled_ts >= order_ts", (o["cancelled_ts"] < o["order_ts"]).sum())

        s = t["sessions"]
        self.add(
            "timestamp",
            "sessions.session_end_ts >= session_start_ts",
            (s["session_end_ts"] < s["session_start_ts"]).sum(),
        )
        reg = s[s["customer_id"].notna()]
        self.add(
            "timestamp",
            "registered session starts after customer signup",
            (reg["session_start_ts"] < reg["customer_id"].astype("int64").map(cust_signup)).sum(),
        )

        sh = t["shipments"]
        sh_order_ts = sh["order_id"].map(order_ts)
        self.add(
            "timestamp", "shipments.shipped_ts >= order_ts", (sh["shipped_ts"] < sh_order_ts).sum()
        )
        self.add(
            "timestamp",
            "shipments.delivered_ts >= shipped_ts",
            (sh["delivered_ts"] < sh["shipped_ts"]).sum(),
        )
        promised = pd.to_datetime(sh["promised_delivery_date"]).dt.tz_localize("UTC")
        self.add(
            "timestamp",
            "promised_delivery_date >= order date",
            (promised < sh_order_ts.dt.floor("D")).sum(),
        )

        pay = t["payments"]
        pay_order_ts = pay["order_id"].map(order_ts)
        self.add(
            "timestamp",
            "payments.attempted_ts >= order_ts",
            (pay["attempted_ts"] < pay_order_ts).sum(),
        )
        self.add(
            "timestamp",
            "payments.paid_ts >= attempted_ts",
            (pay["paid_ts"] < pay["attempted_ts"]).sum(),
        )

        delivered = self._line_delivered()
        r = t["returns"]
        r_del = r["order_item_id"].map(delivered)
        window = pd.Timedelta(days=self.ds.catalog.shared_definitions.return_window_days)
        self.add(
            "timestamp",
            "returns.requested_ts within return window after delivery",
            (
                r_del.isna() | (r["requested_ts"] < r_del) | (r["requested_ts"] > r_del + window)
            ).sum(),
        )
        self.add(
            "timestamp",
            "returns.received_ts >= requested_ts",
            (r["received_ts"] < r["requested_ts"]).sum(),
        )
        # Lifecycle chronology (authorization-first): requested <= decision <= received <= refunded
        for later, earlier in (
            ("approved_ts", "requested_ts"),
            ("rejected_ts", "requested_ts"),
            ("received_ts", "approved_ts"),
            ("refunded_ts", "received_ts"),
        ):
            self.add("timestamp", f"returns.{later} >= {earlier}", (r[later] < r[earlier]).sum())

        rv = t["reviews"]
        ver = rv[
            rv["verified_purchase"] & rv["order_item_id"].notna()
        ]  # flag mismatch checked in reviews()
        v_del = ver["order_item_id"].astype("int64").map(delivered)
        self.add(
            "timestamp",
            "verified review_ts >= delivery of the reviewed line",
            (v_del.isna() | (ver["review_ts"] < v_del)).sum(),
        )
        unv = rv[~rv["verified_purchase"]]
        self.add(
            "timestamp",
            "unverified review_ts >= product created_ts and customer signup_ts",
            (
                (unv["review_ts"] < unv["product_id"].map(prod_created))
                | (unv["review_ts"] < unv["customer_id"].map(cust_signup))
            ).sum(),
        )

    def _return_lifecycle(self, r: pd.DataFrame) -> None:
        """Status <-> timestamp combinations (mirrors the core CHECKs of sql/ddl/004)."""
        version = r["lifecycle_version"]
        legacy, full = version == LEGACY_LIFECYCLE_VERSION, version == CURRENT_LIFECYCLE_VERSION
        approved, rejected = r["approved_ts"].notna(), r["rejected_ts"].notna()
        refunded = r["refunded_ts"].notna()
        status = r["return_status"]
        self.add("business", "returns.lifecycle_version in (1, 2)", (~(legacy | full)).sum())
        self.add(
            "business",
            "legacy returns carry no approval/rejection/refund timestamps",
            (legacy & (approved | rejected | refunded)).sum(),
        )
        self.add(
            "business", "approval and rejection are mutually exclusive", (approved & rejected).sum()
        )
        mismatch = (
            (approved != status.isin(["approved", "received", "refunded"]))
            | (rejected != (status == "rejected"))
            | (refunded != (status == "refunded"))
        )
        self.add("business", "lifecycle timestamps match return_status", (full & mismatch).sum())

    def _line_delivered(self) -> pd.Series:
        items = self.t["order_items"]
        sh = self.t["shipments"].set_index(["order_id", "seller_id"])["delivered_ts"]
        idx = pd.MultiIndex.from_frame(items[["order_id", "seller_id"]])
        values = sh.reindex(idx).to_numpy()
        return pd.Series(values, index=items["order_item_id"].to_numpy())

    # ------------------------------------------------------------------ business rules
    def business(self) -> None:
        t = self.t
        rules = self.ds.catalog.shared_definitions
        cfg = self.ds.config.assumptions
        o, items = t["orders"], t["order_items"]

        qty = items["quantity"].to_numpy(np.int64)
        price, disc, total = (
            _cents(items["unit_price"]),
            _cents(items["discount_amount"]),
            _cents(items["line_total"]),
        )
        self.add(
            "business",
            "line_total = quantity * unit_price - discount_amount",
            (qty * price - disc != total).sum(),
        )
        self.add(
            "business", "line discount >= 0 and line_total >= 0", ((disc < 0) | (total < 0)).sum()
        )
        self.add(
            "business",
            "quantity >= 1 and unit_cost_snapshot <= unit_price",
            ((qty < 1) | (_cents(items["unit_cost_snapshot"]) > price)).sum(),
        )

        by_order = (
            pd.DataFrame({"o": items["order_id"], "gross": qty * price, "disc": disc})
            .groupby("o")
            .sum()
        )
        sub = _cents(o["items_subtotal"])
        odisc = _cents(o["discount_amount"])
        self.add(
            "business",
            "orders.items_subtotal = SUM(quantity * unit_price)",
            (by_order["gross"].reindex(o["order_id"]).to_numpy() != sub).sum(),
        )
        self.add(
            "business",
            "orders.discount_amount = SUM(order_items.discount_amount)",
            (by_order["disc"].reindex(o["order_id"]).to_numpy() != odisc).sum(),
        )
        self.add(
            "business",
            "total = subtotal - discount + shipping + tax",
            (
                sub - odisc + _cents(o["shipping_fee"]) + _cents(o["tax_amount"])
                != _cents(o["total_amount"])
            ).sum(),
        )
        self.add(
            "business",
            "every order has at least one line",
            (~o["order_id"].isin(items["order_id"])).sum(),
        )

        self.add(
            "business",
            "order_status within KPI catalog statuses",
            (~o["order_status"].isin(rules.order_statuses)).sum(),
        )
        is_c = o["order_status"].eq("cancelled")
        self.add(
            "business",
            "cancelled <=> cancelled_ts and cancellation_reason set",
            (is_c != o["cancelled_ts"].notna()).sum()
            + (is_c != o["cancellation_reason"].notna()).sum(),
        )
        self.add(
            "business",
            "cancellation_reason within configured reasons",
            (~o["cancellation_reason"].dropna().isin(list(cfg.orders.cancellation_reasons))).sum(),
        )
        sh = t["shipments"]
        self.add(
            "business",
            "cancelled orders have no shipments",
            sh["order_id"].isin(o.loc[is_c, "order_id"]).sum(),
        )
        self.add(
            "business",
            "shipment_status within vocabulary",
            (~sh["shipment_status"].isin(SHIPMENT_STATUSES)).sum(),
        )
        delivered_flag = (
            sh.assign(d=sh["shipment_status"].eq("delivered")).groupby("order_id")["d"].all()
        )
        status_delivered = o.set_index("order_id")["order_status"].eq("delivered")
        common = delivered_flag.index
        self.add(
            "business",
            "order 'delivered' <=> all its shipments delivered",
            (delivered_flag != status_delivered.reindex(common)).sum(),
        )
        self.add(
            "business",
            "delivered shipments have delivered_ts and only those",
            (sh["shipment_status"].eq("delivered") != sh["delivered_ts"].notna()).sum(),
        )

        pay = t["payments"]
        self.add(
            "business",
            "payment_status within vocabulary",
            (~pay["payment_status"].isin(PAYMENT_STATUSES)).sum(),
        )
        self.add(
            "business",
            "payment_method within configured methods",
            (~pay["payment_method"].isin(list(cfg.payments.methods))).sum(),
        )
        self.add(
            "business",
            "cash_on_delivery never fails",
            (
                pay["payment_method"].eq("cash_on_delivery") & pay["payment_status"].eq("failed")
            ).sum(),
        )
        final = pay[~pay["payment_status"].eq("failed")]
        counts = final.groupby("order_id").size().reindex(o["order_id"]).fillna(0).to_numpy()
        pf = o["cancellation_reason"].eq("payment_failed").to_numpy()
        self.add(
            "business",
            "one non-failed payment per order (none when payment_failed)",
            ((counts != 1) & ~pf).sum() + ((counts != 0) & pf).sum(),
        )
        amt = final.set_index("order_id")["amount"]
        self.add(
            "business",
            "payment amount = order total",
            (_cents(amt) != _cents(o.set_index("order_id").loc[amt.index, "total_amount"])).sum(),
        )
        self.add(
            "business",
            "succeeded/refunded payments have paid_ts; others do not",
            (pay["payment_status"].isin(["succeeded", "refunded"]) != pay["paid_ts"].notna()).sum(),
        )

        r = t["returns"]
        self.add(
            "business",
            "return_status within KPI catalog statuses",
            (~r["return_status"].isin(rules.return_statuses)).sum(),
        )
        self.add(
            "business",
            "return_reason within configured reasons",
            (~r["return_reason"].isin(list(cfg.returns.reasons))).sum(),
        )
        self.add(
            "business", "at most one return per order line", r["order_item_id"].duplicated().sum()
        )
        line_total = items.set_index("order_item_id")["line_total"]
        refund = r["refund_amount"]
        is_ref = r["return_status"].isin(rules.completed_return_statuses)
        bad_refund = (
            (is_ref != refund.notna())
            | (refund <= 0)
            | (_cents(refund.fillna(0)) > _cents(r["order_item_id"].map(line_total)))
        )
        self.add(
            "business", "refund only when refunded, 0 < refund <= line_total", bad_refund.sum()
        )
        self.add(
            "business",
            "received_ts set only for received/refunded returns",
            (r["return_status"].isin(["received", "refunded"]) != r["received_ts"].notna()).sum(),
        )
        self._return_lifecycle(r)
        self.add(
            "business",
            "returns only for delivered lines",
            self._line_delivered().reindex(r["order_item_id"]).isna().sum(),
        )

        cats = t["categories"]
        leaf = cats.loc[cats["parent_category_id"].notna(), "category_id"]
        self.add(
            "business",
            "products are assigned to leaf categories",
            (~t["products"]["category_id"].isin(leaf)).sum(),
        )
        self.add(
            "business",
            "every seller has at least one product",
            (~t["sellers"]["seller_id"].isin(t["products"]["seller_id"])).sum(),
        )
        self.add(
            "business",
            "promo_code within configured codes",
            (~o["promo_code"].dropna().isin(list(cfg.discounts.promo_codes))).sum(),
        )

    # ------------------------------------------------------------------ attribution
    def attribution(self) -> None:
        t = self.t
        rules = self.ds.catalog.conversion_attribution
        sessions, orders = t["sessions"], t["orders"]
        attributed = attr.attribute_orders(sessions, orders, rules)
        conv = attr.session_conversions(sessions, attributed, rules)
        bots = sessions["is_bot_traffic"].to_numpy(bool)
        self.add(
            "attribution",
            "bot sessions never convert",
            (conv["is_converted"].to_numpy() & bots).sum(),
        )
        self.add(
            "attribution",
            "no order references a bot session",
            orders["session_id"].dropna().isin(sessions.loc[bots, "session_id"]).sum(),
        )
        allowed = {attr.ATTRIBUTED, attr.NO_SESSION, attr.OUTSIDE_WINDOW, attr.CUSTOMER_MISMATCH}
        self.add(
            "attribution",
            "attribution reasons limited to generated scenarios",
            (~attributed["reason"].isin(allowed)).sum(),
            "unknown_session / ineligible_session must never occur",
        )
        intended = (
            self.ds.truth["order_attribution_scenario"]["generated_scenario"].astype(str).to_numpy()
        )
        self.add(
            "attribution",
            "reference attribution agrees with generator intent for every order",
            (attributed["reason"].to_numpy() != intended).sum(),
        )

        n_orders = len(orders)
        unattributed_share = float((~attributed["is_attributed"]).mean())
        target = 1.0 - self.ds.config.assumptions.attribution.attributed_order_share
        self.add(
            "attribution",
            "unattributed order share within +/-1pp of config",
            int(abs(unattributed_share - target) > UNATTRIBUTED_TOLERANCE),
            f"{unattributed_share:.4f} vs {target:.4f}",
        )
        sess_conv = conv["is_converted"].to_numpy()
        anon = sessions["customer_id"].isna().to_numpy()
        self.add(
            "attribution",
            "anonymous sessions can convert (at least one does)",
            int((sess_conv & anon).sum() == 0),
        )
        multi = int((conv["attributed_order_count"] > 1).sum())
        self.add("attribution", "multi-order sessions exist and count once", int(multi == 0))
        rate = attr.conversion_rate(conv) or 0.0
        target_rate = self.ds.profile.target_session_conversion_rate
        self.add(
            "attribution",
            "session conversion rate within 5% (relative) of target",
            int(abs(rate / target_rate - 1) > CONVERSION_RELATIVE_TOLERANCE),
            f"{rate:.4f} vs {target_rate:.4f}",
        )

        self.report.metrics["attribution"] = {
            "session_conversion_rate": round(rate, 5),
            "cart_abandonment_rate": round(attr.cart_abandonment_rate(sessions, conv) or 0.0, 5),
            "attributed_order_share": round(1 - unattributed_share, 5),
            "unattributed_reasons": attributed.loc[~attributed["is_attributed"], "reason"]
            .value_counts()
            .to_dict(),
            "converted_sessions": int(sess_conv.sum()),
            "eligible_sessions": int(conv["is_eligible"].sum()),
            "multi_order_sessions": multi,
            "orders_per_converted_session": round(
                float(attributed["is_attributed"].sum()) / max(int(sess_conv.sum()), 1), 4
            ),
            "anonymous_converted_session_share": round(
                float((sess_conv & anon).sum()) / max(int(sess_conv.sum()), 1), 4
            ),
            "bot_session_share": round(float(bots.mean()), 5),
            "anonymous_session_share": round(float(anon.mean()), 5),
            "bounce_rate": round(float(sessions["is_bounce"].mean()), 5),
            "sessions_missing_end_ts": int(sessions["session_end_ts"].isna().sum()),
            "orders": n_orders,
        }

    # ------------------------------------------------------------------ reviews
    def reviews(self) -> None:
        t = self.t
        rv = t["reviews"]
        self.add("reviews", "rating between 1 and 5", (~rv["rating"].between(1, 5)).sum())
        self.add(
            "reviews",
            "verified_purchase = (order_item_id IS NOT NULL)",
            (rv["verified_purchase"] != rv["order_item_id"].notna()).sum(),
        )
        self.add(
            "reviews",
            "at most one review per order line",
            rv["order_item_id"].dropna().duplicated().sum(),
        )
        ver = rv[rv["verified_purchase"] & rv["order_item_id"].notna()]
        items = t["order_items"].set_index("order_item_id")
        order_customer = t["orders"].set_index("order_id")["customer_id"]
        line_customer = (
            items.loc[ver["order_item_id"].astype("int64"), "order_id"]
            .map(order_customer)
            .to_numpy()
        )
        self.add(
            "reviews",
            "verified reviewer is the order's customer",
            (line_customer != ver["customer_id"].to_numpy()).sum(),
        )
        text = rv["review_text"].dropna()
        self.add(
            "reviews",
            "review_text NULL or 1..5000 characters",
            (~text.str.len().between(1, 5000)).sum(),
        )
        self.add("reviews", "unverified reviews exist", int((~rv["verified_purchase"]).sum() == 0))

    # ------------------------------------------------------------------ seller quality diagnostics
    def seller_quality(self) -> None:
        """Full-window seller defect components (diagnostic only. The official trailing-window
        risk tiers are built in Phase 5 from the mart)."""
        t = self.t
        rules = self.ds.catalog.shared_definitions
        items, o, sh, r, rv = (
            t["order_items"],
            t["orders"],
            t["shipments"],
            t["returns"],
            t["reviews"],
        )
        order_info = o.set_index("order_id")[["order_ts", "cancellation_reason"]]
        lines = items[["order_item_id", "order_id", "seller_id"]].join(order_info, on="order_id")
        lines["seller_cancel"] = lines["cancellation_reason"].isin(
            rules.seller_fault_cancellation_reasons
        )

        sla = pd.Timedelta(days=rules.seller_handling_sla_days)
        ship = sh.set_index(["order_id", "seller_id"])["shipped_ts"]
        shipped = ship.reindex(
            pd.MultiIndex.from_frame(lines[["order_id", "seller_id"]])
        ).to_numpy()
        due = lines["order_ts"] + sla
        shipped_s = pd.Series(shipped, index=lines.index)
        observable = (due <= self.snapshot) & ~lines["cancellation_reason"].notna()
        lines["late_handling"] = observable & (shipped_s.isna() | (shipped_s > due))
        fault_ret = r[
            r["return_reason"].isin(rules.seller_fault_return_reasons)
            & ~r["return_status"].eq("rejected")
        ]
        lines["fault_return"] = lines["order_item_id"].isin(fault_ret["order_item_id"])
        neg = rv[rv["order_item_id"].notna() & (rv["rating"] <= rules.negative_review_max_rating)]
        lines["negative_review"] = lines["order_item_id"].isin(neg["order_item_id"].astype("int64"))
        lines["defect"] = lines[
            ["seller_cancel", "late_handling", "fault_return", "negative_review"]
        ].any(axis=1)

        g = lines.groupby("seller_id")
        per = pd.DataFrame(
            {
                "lines": g.size(),
                "defect_rate": g["defect"].mean(),
                "seller_cancellation_rate": g["seller_cancel"].mean(),
                "late_handling_rate": g["late_handling"].mean(),
                "seller_fault_return_rate": g["fault_return"].mean(),
            }
        )
        ratings = rv[rv["verified_purchase"]].groupby("seller_id")["rating"].mean()
        per["avg_verified_rating"] = ratings
        latent = self.ds.truth["seller_latent"].set_index("seller_id")["latent_quality"]
        per["latent_quality"] = latent
        eligible = per[per["lines"] >= rules.min_seller_lines_for_rate]
        rho = (
            float(eligible["defect_rate"].corr(eligible["latent_quality"], method="spearman"))
            if len(eligible) >= MIN_SELLERS_FOR_CORRELATION
            else 0.0
        )
        self.add(
            "seller_quality",
            "defect rate decreases with latent seller quality (Spearman < -0.3)",
            int(not rho < MAX_QUALITY_DEFECT_SPEARMAN),
            f"spearman={rho:.3f} over {len(eligible)} sellers",
        )
        tiers = t["sellers"].set_index("seller_id")["seller_tier"]
        tier_q = latent.groupby(tiers).mean()
        ordered = bool(tier_q.get("gold", 0) > tier_q.get("silver", 0) > tier_q.get("bronze", 0))
        self.add(
            "seller_quality",
            "latent quality ordered gold > silver > bronze",
            int(not ordered),
            str({k: round(float(v), 3) for k, v in tier_q.items()}),
        )
        q = eligible["defect_rate"].quantile([0.1, 0.5, 0.9])
        self.add(
            "seller_quality",
            "meaningful spread in seller defect rate (p90 >= 2 x p10)",
            int(not q[0.9] >= MIN_DEFECT_SPREAD * max(q[0.1], 1e-9)),
            f"p10={q[0.1]:.4f} p50={q[0.5]:.4f} p90={q[0.9]:.4f}",
        )

        thresholds = self._risk_thresholds()
        breach: dict[str, dict[str, float]] = {}
        for metric, rule in thresholds.items():
            if metric not in eligible:
                continue
            col = eligible[metric].dropna()
            worse_high = (
                col >= rule["high"]
                if rule["direction"] == "higher_is_worse"
                else col <= rule["high"]
            )
            worse_med = (
                col >= rule["medium"]
                if rule["direction"] == "higher_is_worse"
                else col <= rule["medium"]
            )
            breach[metric] = {
                "share_beyond_medium": round(float(worse_med.mean()), 4),
                "share_beyond_high": round(float(worse_high.mean()), 4),
            }
        self.report.metrics["seller_quality"] = {
            "note": (
                "Full-window diagnostic using KPI catalog definitions. "
                "Not the official trailing-90-day risk tiers."
            ),
            "sellers_with_min_volume": len(eligible),
            "sellers_below_min_volume": int(
                (per["lines"] < rules.min_seller_lines_for_rate).sum()
                + (len(t["sellers"]) - len(per))
            ),
            "spearman_defect_vs_latent_quality": round(rho, 4),
            "defect_rate_quantiles": {str(k): round(float(v), 4) for k, v in q.items()},
            "latent_quality_by_tier": {k: round(float(v), 4) for k, v in tier_q.items()},
            "threshold_breach_shares": breach,
            "component_means": {
                c: round(float(eligible[c].mean()), 4)
                for c in [
                    "seller_cancellation_rate",
                    "late_handling_rate",
                    "seller_fault_return_rate",
                    "avg_verified_rating",
                ]
            },
        }

    def _risk_thresholds(self) -> dict[str, dict[str, Any]]:
        path = PROJECT_ROOT / "config" / "seller_risk_rules.yaml"
        with path.open(encoding="utf-8") as fh:
            metrics: dict[str, dict[str, Any]] = yaml.safe_load(fh)["metrics"]
        return {("defect_rate" if k == "seller_defect_rate" else k): v for k, v in metrics.items()}

    # ------------------------------------------------------------------ descriptive profile
    def profile(self) -> None:
        t = self.t
        o, items, sh, r, rv, pay = (
            t["orders"],
            t["order_items"],
            t["shipments"],
            t["returns"],
            t["reviews"],
            t["payments"],
        )
        delivered_lines = self._line_delivered().notna()
        sh_del = sh[sh["shipment_status"].eq("delivered")]
        promised = pd.to_datetime(sh_del["promised_delivery_date"]).dt.tz_localize("UTC")
        on_time = (sh_del["delivered_ts"].dt.floor("D") <= promised).mean()
        order_ts = o.set_index("order_id")["order_ts"]
        delivery_days = (
            sh_del["delivered_ts"] - sh_del["order_id"].map(order_ts)
        ).dt.total_seconds() / 86400
        yearly = o["order_ts"].dt.year.value_counts().sort_index()
        sellers_per_order = items.groupby("order_id")["seller_id"].nunique()
        orders_per_customer = o.groupby("customer_id").size()
        self.report.metrics["profile"] = {
            "row_counts": {k: len(v) for k, v in t.items()},
            "items_per_order": round(len(items) / len(o), 4),
            "multi_seller_order_share": round(float((sellers_per_order > 1).mean()), 4),
            "orders_by_year": {int(k): int(v) for k, v in yearly.items()},
            "realized_yoy_order_growth": {
                int(y): round(float(yearly[y] / yearly[y - 1] - 1), 4) for y in yearly.index[1:]
            },
            "purchasing_customers": int(o["customer_id"].nunique()),
            "repeat_customer_share": round(float((orders_per_customer > 1).mean()), 4),
            "order_status": o["order_status"].value_counts().to_dict(),
            "cancellation_rate": round(float(o["order_status"].eq("cancelled").mean()), 5),
            "cancellation_reason_share_of_orders": (
                o["cancellation_reason"].value_counts() / len(o)
            )
            .round(5)
            .to_dict(),
            "promo_order_share": round(float(o["promo_code"].notna().mean()), 4),
            "line_discount_share": round(float((items["discount_amount"] > 0).mean()), 4),
            "payment_first_attempt_failure_rate": round(
                float(pay["payment_status"].eq("failed").sum() / len(o)), 5
            ),
            "payment_status": pay["payment_status"].value_counts().to_dict(),
            "shipment_status": sh["shipment_status"].value_counts().to_dict(),
            "on_time_delivery_rate_delivered": round(float(on_time), 4),
            "avg_delivery_days": round(float(delivery_days.mean()), 3),
            "item_return_rate_delivered": round(
                float(len(r) / max(int(delivered_lines.sum()), 1)), 4
            ),
            "return_status": r["return_status"].value_counts().to_dict(),
            "return_reason": r["return_reason"].value_counts().to_dict(),
            "reviews_verified": int(rv["verified_purchase"].sum()),
            "reviews_unverified": int((~rv["verified_purchase"]).sum()),
            "verified_review_rate_delivered": round(
                float(rv["verified_purchase"].sum() / max(int(delivered_lines.sum()), 1)), 4
            ),
            "rating_distribution": (
                rv["rating"].value_counts(normalize=True).sort_index().round(4)
            ).to_dict(),
            "review_text_share": round(float(rv["review_text"].notna().mean()), 4),
        }


CHECK_FAMILIES = (
    "primary_key",
    "nullability",
    "foreign_key",
    "timestamp",
    "business",
    "attribution",
    "reviews",
    "seller_quality",
    "profile",
)


def run_quality_checks(ds: GeneratedDataset, only: set[str] | None = None) -> QualityReport:
    """Run all check families (or the subset in ``only``) and return the report."""
    c = _Checker(ds)
    methods = {
        "primary_key": c.primary_keys,
        "nullability": c.nullability,
        "foreign_key": c.foreign_keys,
        "timestamp": c.timestamps,
        "business": c.business,
        "attribution": c.attribution,
        "reviews": c.reviews,
        "seller_quality": c.seller_quality,
        "profile": c.profile,
    }
    unknown = (only or set()) - set(methods)
    if unknown:
        raise ValueError(f"unknown check families: {sorted(unknown)}")
    for family in CHECK_FAMILIES:
        if only is None or family in only:
            methods[family]()
    return c.report
