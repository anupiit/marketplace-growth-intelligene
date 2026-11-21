"""Shared helpers for mart integration tests."""

from __future__ import annotations

from decimal import Decimal
from typing import Any

import pandas as pd
from sqlalchemy import Engine, text

from mgip.analytics import kpi_reference as kref
from mgip.analytics.kpi_catalog import load_kpi_catalog
from mgip.pipeline.transform import load_risk_rules

RATIO_TOLERANCE = Decimal("1e-15")
FLOAT_TOLERANCE = Decimal("1e-8")  # avg_delivery_days: mart stores per-shipment days at 6 decimals


def sql_summary(engine: Engine) -> dict[str, Any]:
    with engine.connect() as conn:
        return {r.kpi_id: r for r in conn.execute(text("SELECT * FROM mart.v_kpi_summary")).all()}


def ref_params(engine: Engine) -> kref.RefParams:
    with engine.connect() as conn:
        snap, start = conn.execute(
            text("SELECT snapshot_ts, window_start_date FROM mart.kpi_params")
        ).one()
    return kref.RefParams(
        pd.Timestamp(snap).tz_convert("UTC"),
        pd.Timestamp(start),
        load_kpi_catalog(),
        load_risk_rules(),
    )


def kpi_mismatches(engine: Engine) -> list[str]:
    """Compare every SQL KPI to the independent Python reference. Empty list = exact parity."""
    params = ref_params(engine)
    ref = kref.compute_kpis(kref.load_core(engine), params)
    sql = sql_summary(engine)
    problems = []
    if set(sql) != set(ref) or set(sql) != set(params.catalog.ids):
        problems.append(f"KPI ids differ: sql={sorted(sql)} ref={sorted(ref)}")
    for kpi_id, v in ref.items():
        expected, actual = kref.to_decimal(v.value), sql[kpi_id].value
        if expected is None or actual is None:
            if expected is not actual and not (expected is None and actual is None):
                problems.append(f"{kpi_id}: sql={actual} ref={expected} (NULL handling)")
            continue
        tol = FLOAT_TOLERANCE if kpi_id == "avg_delivery_days" else RATIO_TOLERANCE
        if abs(Decimal(actual) - expected) > tol * max(Decimal(1), abs(expected)):
            problems.append(f"{kpi_id}: sql={actual} ref={expected}")
    return problems


def mart_digest(engine: Engine) -> dict[str, str]:
    """Content fingerprint of every mart table (excluding the build timestamp)."""
    with engine.connect() as conn:
        tables = (
            conn.execute(
                text("SELECT tablename FROM pg_tables WHERE schemaname = 'mart' ORDER BY tablename")
            )
            .scalars()
            .all()
        )
        out = {}
        for t in tables:
            cols = conn.execute(
                text(
                    "SELECT string_agg(quote_ident(column_name), ', ' ORDER BY ordinal_position) "
                    "FROM information_schema.columns WHERE table_schema = 'mart' AND table_name = :t "
                    "AND column_name <> 'built_at'"
                ),
                {"t": t},
            ).scalar_one()
            out[t] = conn.execute(
                text(
                    f"SELECT md5(string_agg(x::text, '|' ORDER BY x::text)) FROM (SELECT {cols} FROM mart.{t}) x"
                )
            ).scalar_one()
    return out
