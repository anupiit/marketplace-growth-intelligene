"""The quality checks must fail on corrupted data, not only pass on clean data."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import replace

import pandas as pd
import pytest

from mgip.generation.generator import GeneratedDataset
from mgip.generation.quality import run_quality_checks


def corrupt(
    ds: GeneratedDataset, table: str, fn: Callable[[pd.DataFrame], pd.DataFrame]
) -> GeneratedDataset:
    return replace(ds, tables={**ds.tables, table: fn(ds.tables[table].copy())})


def _set(df: pd.DataFrame, col: str, value: object, row: int = 0) -> pd.DataFrame:
    df.loc[df.index[row], col] = value
    return df


def _bot_order(ds: GeneratedDataset) -> GeneratedDataset:
    bot = ds.tables["sessions"].loc[ds.tables["sessions"]["is_bot_traffic"]].iloc[0]

    def link(o: pd.DataFrame) -> pd.DataFrame:
        o.loc[o.index[0], ["session_id", "order_ts"]] = [bot["session_id"], bot["session_start_ts"]]
        return o

    return corrupt(ds, "orders", link)


CASES = [
    (
        "primary_key",
        "customers.customer_id unique",
        lambda ds: corrupt(ds, "customers", lambda d: _set(d, "customer_id", 2, 0)),
    ),
    (
        "foreign_key",
        "order_items.product_id -> products.product_id",
        lambda ds: corrupt(ds, "order_items", lambda d: _set(d, "product_id", 10**9)),
    ),
    (
        "foreign_key",
        "order_items.(product_id, seller_id) matches products",
        lambda ds: corrupt(
            ds, "order_items", lambda d: _set(d, "seller_id", int(d["seller_id"].iloc[0]) % 150 + 1)
        ),
    ),
    (
        "nullability",
        "orders.order_status NOT NULL",
        lambda ds: corrupt(ds, "orders", lambda d: _set(d, "order_status", None)),
    ),
    (
        "timestamp",
        "shipments.delivered_ts >= shipped_ts",
        lambda ds: corrupt(
            ds,
            "shipments",
            lambda d: _set(d, "delivered_ts", d["shipped_ts"].iloc[0] - pd.Timedelta(days=1)),
        ),
    ),
    (
        "business",
        "total = subtotal - discount + shipping + tax",
        lambda ds: corrupt(
            ds, "orders", lambda d: _set(d, "total_amount", float(d["total_amount"].iloc[0]) + 0.01)
        ),
    ),
    (
        "business",
        "at most one return per order line",
        lambda ds: corrupt(
            ds, "returns", lambda d: _set(d, "order_item_id", int(d["order_item_id"].iloc[1]))
        ),
    ),
    (
        "reviews",
        "rating between 1 and 5",
        lambda ds: corrupt(ds, "reviews", lambda d: _set(d, "rating", 6)),
    ),
    (
        "reviews",
        "verified_purchase = (order_item_id IS NOT NULL)",
        lambda ds: corrupt(
            ds,
            "reviews",
            lambda d: _set(d, "verified_purchase", False, int(d.index[d["verified_purchase"]][0])),
        ),
    ),
    # A bot-linked order is ineligible by the KPI rules (so never "converted"); the link itself is the defect
    ("attribution", "no order references a bot session", _bot_order),
]


@pytest.mark.parametrize(("family", "check_prefix", "mutate"), CASES, ids=[c[1] for c in CASES])
def test_check_detects_corruption(
    dev_dataset: GeneratedDataset,
    family: str,
    check_prefix: str,
    mutate: Callable[[GeneratedDataset], GeneratedDataset],
) -> None:
    clean = run_quality_checks(dev_dataset, only={family})
    assert clean.passed
    report = run_quality_checks(mutate(dev_dataset), only={family})
    failing = [c.name for c in report.failed()]
    assert any(name.startswith(check_prefix) for name in failing), failing
