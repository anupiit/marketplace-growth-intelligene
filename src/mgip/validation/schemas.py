"""Pandera schemas for the 11 core tables, built from the schema contract plus value domains.

Value domains come from the KPI catalog (order and return statuses) and the run's own
generation config snapshot (channels, reasons, methods, ...), so nothing is duplicated by hand.
Arrow types are already verified exactly by the reader. Pandera adds nullability, primary-key
uniqueness, domains and ranges on the typed pandas view.
"""

from __future__ import annotations

from typing import Any

import pandas as pd
import pandera.pandas as pa_
from pandera.errors import SchemaErrors

from mgip.analytics.kpi_catalog import KpiCatalog
from mgip.generation.config import GeneratorConfig
from mgip.generation.quality import _cents
from mgip.generation.schema import PAYMENT_STATUSES, SHIPMENT_STATUSES, TABLES

CheckList = list[pa_.Check]
ONE_IN_CENTS = 100  # a rate of 1.0 in hundredths


def _money_non_negative() -> pa_.Check:
    return pa_.Check(lambda s: pd.Series(_cents(s) >= 0, index=s.index), name="money_non_negative")


def _money_positive() -> pa_.Check:
    return pa_.Check(lambda s: pd.Series(_cents(s) > 0, index=s.index), name="money_positive")


def value_checks(config: GeneratorConfig, catalog: KpiCatalog) -> dict[tuple[str, str], CheckList]:
    a = config.assumptions
    rules = catalog.shared_definitions
    isin = pa_.Check.isin
    return {
        ("categories", "commission_rate"): [
            pa_.Check(
                lambda s: pd.Series((_cents(s) > 0) & (_cents(s) < ONE_IN_CENTS), index=s.index),
                name="commission_in_(0,1)",
            )
        ],
        ("customers", "region"): [isin(list(a.customers.regions))],
        ("customers", "acquisition_channel"): [isin(list(a.customers.acquisition_channels))],
        ("customers", "country"): [pa_.Check.str_matches(r"^[A-Z]{2}$")],
        ("sellers", "region"): [isin(list(a.customers.regions))],
        ("sellers", "seller_tier"): [isin(list(a.sellers.tiers))],
        ("products", "list_price"): [_money_positive()],
        ("products", "unit_cost"): [_money_positive()],
        ("products", "weight_g"): [pa_.Check.gt(0)],
        ("sessions", "channel"): [isin(list(a.sessions.channel_mix))],
        ("sessions", "device_type"): [isin(list(a.sessions.device_mix))],
        ("sessions", "landing_page_type"): [isin(list(a.sessions.landing_pages))],
        ("sessions", "pages_viewed"): [pa_.Check.ge(1)],
        ("orders", "order_status"): [isin(list(rules.order_statuses))],
        ("orders", "currency"): [isin([config.currency])],
        ("orders", "promo_code"): [isin(list(a.discounts.promo_codes))],
        ("orders", "cancellation_reason"): [isin(list(a.orders.cancellation_reasons))],
        **{
            ("orders", c): [_money_non_negative()]
            for c in (
                "items_subtotal",
                "discount_amount",
                "shipping_fee",
                "tax_amount",
                "total_amount",
            )
        },
        ("order_items", "quantity"): [pa_.Check.in_range(1, a.orders.max_quantity)],
        ("order_items", "unit_price"): [_money_positive()],
        ("order_items", "unit_cost_snapshot"): [_money_positive()],
        ("order_items", "discount_amount"): [_money_non_negative()],
        ("order_items", "line_total"): [_money_non_negative()],
        ("payments", "payment_method"): [isin(list(a.payments.methods))],
        ("payments", "payment_status"): [isin(list(PAYMENT_STATUSES))],
        ("payments", "amount"): [_money_non_negative()],
        ("payments", "installments"): [isin([int(k) for k in a.payments.credit_card_installments])],
        ("shipments", "carrier"): [isin(list(a.shipments.carriers))],
        ("shipments", "shipping_method"): [isin(list(a.shipments.methods))],
        ("shipments", "shipment_status"): [isin(list(SHIPMENT_STATUSES))],
        ("returns", "return_reason"): [isin(list(a.returns.reasons))],
        ("returns", "return_status"): [isin(list(rules.return_statuses))],
        ("returns", "refund_amount"): [_money_positive()],
        ("reviews", "rating"): [pa_.Check.in_range(1, 5)],
        ("reviews", "review_text"): [pa_.Check.str_length(1, 5000)],
    }


def build_schemas(config: GeneratorConfig, catalog: KpiCatalog) -> dict[str, pa_.DataFrameSchema]:
    checks = value_checks(config, catalog)
    schemas: dict[str, pa_.DataFrameSchema] = {}
    for name, contract in TABLES.items():
        columns = {
            c.name: pa_.Column(
                dtype=None,  # exact Arrow types are verified by the reader
                nullable=c.nullable,
                unique=c.name == contract.primary_key,
                checks=checks.get((name, c.name), []),
                required=True,
            )
            for c in contract.columns
        }
        schemas[name] = pa_.DataFrameSchema(columns, strict=True, ordered=True, name=name)
    return schemas


def run_pandera(
    frames: dict[str, pd.DataFrame], schemas: dict[str, pa_.DataFrameSchema]
) -> list[dict[str, Any]]:
    """Validate every table lazily. One result per table, plus one per failing (column, check)."""
    results: list[dict[str, Any]] = []
    for name, schema in schemas.items():
        try:
            schema.validate(frames[name], lazy=True)
        except SchemaErrors as exc:
            fc = exc.failure_cases
            results.append(
                {
                    "name": f"{name}: pandera schema",
                    "violations": len(fc),
                    "detail": f"{len(fc)} failure case(s)",
                }
            )
            for (column, check), group in fc.groupby(["column", "check"], dropna=False):
                sample = ", ".join(map(str, group["failure_case"].head(3).tolist()))
                results.append(
                    {
                        "name": f"{name}.{column}: {check}",
                        "violations": len(group),
                        "detail": f"e.g. {sample}",
                    }
                )
        else:
            results.append({"name": f"{name}: pandera schema", "violations": 0, "detail": ""})
    return results
