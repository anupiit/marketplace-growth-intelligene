"""Every column of mart.ml_seller_features / ml_seller_risk_labels vs the pandas reference."""

from __future__ import annotations

from decimal import Decimal
from fractions import Fraction
from typing import Any

import pandas as pd
from sqlalchemy import Engine, text

from mgip.ml.seller_risk import reference as mref
from mgip.ml.seller_risk.config import SellerRiskMlConfig, load_ml_config
from tests.integration.mart_helpers import ref_params

EXACT_TOL = Fraction(1, 10**12)  # SQL NUMERIC division keeps >= 16 significant digits
FLOAT_TOL = 1e-9
FLOAT_COLUMNS = {"avg_handling_hours", "avg_delivery_days"}
KEY = ["snapshot_date", "seller_id"]


def _missing(v: Any) -> bool:
    return v is None or (isinstance(v, float) and pd.isna(v)) or v is pd.NaT


def _equal(col: str, a: Any, b: Any) -> bool:
    if _missing(a) or _missing(b):
        return _missing(a) and _missing(b)
    if col in FLOAT_COLUMNS:
        return abs(float(a) - float(b)) <= FLOAT_TOL * max(1.0, abs(float(b)))
    if isinstance(a, Decimal) or isinstance(b, (Fraction, Decimal)):
        return (
            abs(
                Fraction(Decimal(str(a)))
                - Fraction(Decimal(str(b)) if isinstance(b, Decimal) else b)
            )
            <= EXACT_TOL
        )
    if isinstance(b, pd.Timestamp) or hasattr(a, "year"):
        return pd.Timestamp(a) == pd.Timestamp(b)
    return bool(a == b)


def frame_mismatches(sql: pd.DataFrame, ref: pd.DataFrame) -> list[str]:
    if len(sql) != len(ref):
        return [f"row count: sql={len(sql)} ref={len(ref)}"]
    problems = []
    for col in sql.columns:
        if col not in ref.columns:
            problems.append(f"{col}: missing in reference")
            continue
        bad = sum(not _equal(col, x, y) for x, y in zip(sql[col], ref[col], strict=True))
        if bad:
            problems.append(f"{col}: {bad} rows differ")
    return problems


def ml_mismatches(
    engine: Engine, cfg: SellerRiskMlConfig | None = None
) -> tuple[list[str], dict[str, pd.DataFrame]]:
    cfg = cfg or load_ml_config()
    p = ref_params(engine)
    inp = mref.load_inputs(engine, p)
    ref = {
        "ml_seller_features": mref.compute_features(inp, p, cfg),
        "ml_seller_risk_labels": mref.compute_labels(inp, p, cfg),
    }
    problems: list[str] = []
    sql: dict[str, pd.DataFrame] = {}
    with engine.connect() as conn:
        for name, ref_df in ref.items():
            s = pd.read_sql(
                text(f"SELECT * FROM mart.{name} ORDER BY snapshot_date, seller_id"),
                conn,
                coerce_float=False,
            )
            r = ref_df.assign(snapshot_date=pd.to_datetime(ref_df["snapshot_date"])).sort_values(
                KEY
            )
            sql[name] = s
            problems += [f"{name}.{m}" for m in frame_mismatches(s, r.reset_index(drop=True))]
    return problems, sql
