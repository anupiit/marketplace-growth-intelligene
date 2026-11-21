"""Every column of mart.seller_risk_rule_tiers vs the independent Python reference."""

from __future__ import annotations

from decimal import Decimal
from fractions import Fraction
from typing import Any

import pandas as pd
from sqlalchemy import Engine, text

from mgip.analytics import kpi_reference as kref

RISK_COLUMNS = (
    "seller_id", "snapshot_date", "window_start", "window_end", "lines", "defect_lines",
    "seller_fault_cancel_lines", "late_handling_lines", "seller_fault_return_lines",
    "verified_reviews", "seller_defect_rate", "seller_cancellation_rate", "late_handling_rate",
    "seller_fault_return_rate", "avg_verified_rating", "risk_tier", "breached_high",
    "breached_medium",
)  # fmt: skip
RATE_COLUMNS = (
    "seller_defect_rate", "seller_cancellation_rate", "late_handling_rate",
    "seller_fault_return_rate", "avg_verified_rating",
)  # fmt: skip
# SQL NUMERIC division keeps >= 16 significant digits; the reference is an exact Fraction.
RATE_TOLERANCE = Fraction(1, 10**12)


def _rate_equal(sql: Any, ref: Any) -> bool:
    if sql is None or ref is None or (isinstance(sql, float) and pd.isna(sql)):
        return (sql is None or pd.isna(sql)) and ref is None
    return abs(Fraction(Decimal(str(sql))) - Fraction(ref)) <= RATE_TOLERANCE


def risk_mismatches(
    engine: Engine, core: dict[str, pd.DataFrame], params: kref.RefParams
) -> tuple[list[str], pd.DataFrame]:
    """(problems, sql frame). Problems list each column that differs, with a count."""
    ref = (
        kref.compute_risk_tiers(core, params)
        .sort_values(["snapshot_date", "seller_id"])
        .reset_index(drop=True)
    )
    with engine.connect() as conn:
        sql = pd.read_sql(
            text(
                f"SELECT {', '.join(RISK_COLUMNS)} FROM mart.seller_risk_rule_tiers "
                "ORDER BY snapshot_date, seller_id"
            ),
            conn,
            coerce_float=False,
        )
    if len(ref) != len(sql):
        return [f"row count: sql={len(sql)} ref={len(ref)}"], sql
    problems = []
    for col in RISK_COLUMNS:
        a, b = sql[col].tolist(), ref[col].tolist()
        if col in RATE_COLUMNS:
            bad = sum(not _rate_equal(x, y) for x, y in zip(a, b, strict=True))
        elif col in {"snapshot_date", "window_start", "window_end"}:
            bad = sum(pd.Timestamp(x) != pd.Timestamp(y) for x, y in zip(a, b, strict=True))
        elif col in {"breached_high", "breached_medium"}:
            bad = sum(sorted(x) != sorted(y) for x, y in zip(a, b, strict=True))
        else:
            bad = sum(x != y for x, y in zip(a, b, strict=True))
        if bad:
            problems.append(f"{col}: {bad} rows differ")
    return problems, sql
