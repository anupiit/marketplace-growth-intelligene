"""Integer-cent money helpers. All money math happens in int64 cents. Floats are never summed."""

from __future__ import annotations

import numpy as np


def to_cents(amount: np.ndarray | float) -> np.ndarray:
    return np.rint(np.asarray(amount, dtype=np.float64) * 100.0).astype(np.int64)


def pct_of_cents(cents: np.ndarray, pct: np.ndarray | float) -> np.ndarray:
    """floor(cents * pct), the convention for discounts (never over-discount)."""
    return np.floor(cents * np.asarray(pct, dtype=np.float64)).astype(np.int64)


def round_half_up(cents: np.ndarray, rate: float) -> np.ndarray:
    """Round-half-up of cents * rate, the convention for tax."""
    return np.floor(cents * rate + 0.5).astype(np.int64)


def cents_to_float(cents: np.ndarray) -> np.ndarray:
    """For DataFrame display only. Exact for |cents| < 2**53."""
    return np.asarray(cents, dtype=np.int64) / 100.0
