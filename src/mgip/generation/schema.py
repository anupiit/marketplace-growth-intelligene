"""Physical schema of the generated raw layer (Parquet), one entry per core table.

This is the contract between Phase 2 (generator) and Phase 3 (validation + load). Money
columns are ``decimal(12,2)`` to match ``NUMERIC(12,2)``. Timestamps are UTC microseconds.
Tables are listed in foreign-key dependency order.
"""

from __future__ import annotations

from dataclasses import dataclass

import pyarrow as pa

SCHEMA_VERSION = "2.1.0"  # 2.1.0: return lifecycle columns (Phase 5B)

MONEY = pa.decimal128(12, 2)
RATE = pa.decimal128(5, 4)
TS = pa.timestamp("us", tz="UTC")


@dataclass(frozen=True)
class Column:
    name: str
    type: pa.DataType
    nullable: bool = False


@dataclass(frozen=True)
class TableSchema:
    name: str
    primary_key: str
    columns: tuple[Column, ...]

    @property
    def column_names(self) -> list[str]:
        return [c.name for c in self.columns]

    def arrow_schema(self) -> pa.Schema:
        return pa.schema([pa.field(c.name, c.type, nullable=c.nullable) for c in self.columns])


def _t(name: str, pk: str, *cols: Column) -> TableSchema:
    return TableSchema(name, pk, cols)


C = Column
TABLES: dict[str, TableSchema] = {
    t.name: t
    for t in (
        _t(
            "categories",
            "category_id",
            C("category_id", pa.int32()),
            C("category_name", pa.string()),
            C("parent_category_id", pa.int32(), nullable=True),
            C("commission_rate", RATE),
        ),
        _t(
            "customers",
            "customer_id",
            C("customer_id", pa.int64()),
            C("signup_ts", TS),
            C("country", pa.string()),
            C("region", pa.string()),
            C("city", pa.string()),
            C("acquisition_channel", pa.string()),
            C("marketing_opt_in", pa.bool_()),
        ),
        _t(
            "sellers",
            "seller_id",
            C("seller_id", pa.int64()),
            C("seller_name", pa.string()),
            C("onboarded_ts", TS),
            C("country", pa.string()),
            C("region", pa.string()),
            C("seller_tier", pa.string()),
            C("primary_category_id", pa.int32()),
        ),
        _t(
            "products",
            "product_id",
            C("product_id", pa.int64()),
            C("seller_id", pa.int64()),
            C("category_id", pa.int32()),
            C("product_name", pa.string()),
            C("brand", pa.string()),
            C("list_price", MONEY),
            C("unit_cost", MONEY),
            C("weight_g", pa.int32()),
            C("created_ts", TS),
            C("is_active", pa.bool_()),
        ),
        _t(
            "sessions",
            "session_id",
            C("session_id", pa.int64()),
            C("customer_id", pa.int64(), nullable=True),
            C("session_start_ts", TS),
            C("session_end_ts", TS, nullable=True),
            C("channel", pa.string()),
            C("device_type", pa.string()),
            C("landing_page_type", pa.string()),
            C("pages_viewed", pa.int16()),
            C("added_to_cart", pa.bool_()),
            C("is_bounce", pa.bool_()),
            C("is_bot_traffic", pa.bool_()),
        ),
        _t(
            "orders",
            "order_id",
            C("order_id", pa.int64()),
            C("customer_id", pa.int64()),
            C("session_id", pa.int64(), nullable=True),
            C("order_ts", TS),
            C("order_status", pa.string()),
            C("currency", pa.string()),
            C("items_subtotal", MONEY),
            C("discount_amount", MONEY),
            C("shipping_fee", MONEY),
            C("tax_amount", MONEY),
            C("total_amount", MONEY),
            C("promo_code", pa.string(), nullable=True),
            C("cancelled_ts", TS, nullable=True),
            C("cancellation_reason", pa.string(), nullable=True),
        ),
        _t(
            "order_items",
            "order_item_id",
            C("order_item_id", pa.int64()),
            C("order_id", pa.int64()),
            C("product_id", pa.int64()),
            C("seller_id", pa.int64()),
            C("quantity", pa.int16()),
            C("unit_price", MONEY),
            C("unit_cost_snapshot", MONEY),
            C("discount_amount", MONEY),
            C("line_total", MONEY),
        ),
        _t(
            "payments",
            "payment_id",
            C("payment_id", pa.int64()),
            C("order_id", pa.int64()),
            C("payment_method", pa.string()),
            C("payment_status", pa.string()),
            C("amount", MONEY),
            C("installments", pa.int16()),
            C("attempted_ts", TS),
            C("paid_ts", TS, nullable=True),
        ),
        _t(
            "shipments",
            "shipment_id",
            C("shipment_id", pa.int64()),
            C("order_id", pa.int64()),
            C("seller_id", pa.int64()),
            C("carrier", pa.string()),
            C("shipping_method", pa.string()),
            C("shipped_ts", TS, nullable=True),
            C("promised_delivery_date", pa.date32()),
            C("delivered_ts", TS, nullable=True),
            C("shipment_status", pa.string()),
        ),
        _t(
            "returns",
            "return_id",
            C("return_id", pa.int64()),
            C("order_item_id", pa.int64()),
            C("requested_ts", TS),
            C("return_reason", pa.string()),
            C("return_status", pa.string()),
            C("refund_amount", MONEY, nullable=True),
            C("received_ts", TS, nullable=True),
            # Schema 2.1.0 (Phase 5B): return lifecycle. Appended, matching ALTER TABLE ADD COLUMN.
            C("approved_ts", TS, nullable=True),
            C("rejected_ts", TS, nullable=True),
            C("refunded_ts", TS, nullable=True),
            C("lifecycle_version", pa.int16()),  # 1 = legacy (undated decisions), 2 = full
        ),
        _t(
            "reviews",
            "review_id",
            C("review_id", pa.int64()),
            C("order_item_id", pa.int64(), nullable=True),
            C("customer_id", pa.int64()),
            C("seller_id", pa.int64()),
            C("product_id", pa.int64()),
            C("rating", pa.int16()),
            C("review_text", pa.string(), nullable=True),
            C("review_ts", TS),
            C("verified_purchase", pa.bool_()),
        ),
    )
}

TABLE_ORDER: tuple[str, ...] = tuple(TABLES)

# ---------------------------------------------------------------------------------------------
# Older schema versions that can still be validated and loaded. A 2.0.0 run has no lifecycle
# columns: it is verified against its own contract, then upgraded with NULL timestamps (unknown,
# never guessed) and lifecycle_version = 1.
LIFECYCLE_COLUMNS: tuple[str, ...] = (
    "approved_ts",
    "rejected_ts",
    "refunded_ts",
    "lifecycle_version",
)
LEGACY_LIFECYCLE_VERSION = 1
CURRENT_LIFECYCLE_VERSION = 2
SCHEMA_V2_0 = "2.0.0"


def _without(table: TableSchema, names: tuple[str, ...]) -> TableSchema:
    return TableSchema(
        table.name, table.primary_key, tuple(c for c in table.columns if c.name not in names)
    )


CONTRACTS: dict[str, dict[str, TableSchema]] = {
    SCHEMA_VERSION: TABLES,
    SCHEMA_V2_0: {**TABLES, "returns": _without(TABLES["returns"], LIFECYCLE_COLUMNS)},
}
SUPPORTED_SCHEMA_VERSIONS: tuple[str, ...] = tuple(CONTRACTS)


def contract_for(schema_version: str) -> dict[str, TableSchema]:
    if schema_version not in CONTRACTS:
        raise KeyError(schema_version)
    return CONTRACTS[schema_version]


def upgrade_table(name: str, table: pa.Table, schema_version: str) -> pa.Table:
    """Bring a verified older-version table to the current contract (additive only)."""
    if schema_version == SCHEMA_VERSION or name != "returns":
        return table
    n = table.num_rows
    for col in TABLES["returns"].columns:
        if col.name in table.column_names:
            continue
        if col.name == "lifecycle_version":
            arr = pa.array([LEGACY_LIFECYCLE_VERSION] * n, type=col.type)
        else:
            arr = pa.nulls(n, type=col.type)
        table = table.append_column(pa.field(col.name, col.type, nullable=col.nullable), arr)
    return table.cast(TABLES["returns"].arrow_schema())


# Generator status vocabularies (order and return statuses come from the KPI catalog)
PAYMENT_STATUSES = ("succeeded", "failed", "refunded", "pending", "cancelled")
SHIPMENT_STATUSES = ("label_created", "in_transit", "delivered", "lost")
