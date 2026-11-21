"""Kaplan-Meier estimator for right-censored durations (numpy only, no extra dependency).

Convention for ties: at a time t, events are processed before censorings (censored subjects are
still at risk at t). This is the standard product-limit convention.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def kaplan_meier(durations: np.ndarray, events: np.ndarray) -> pd.DataFrame:
    """Return the step function: time, at_risk, events, censored, survival (S(t) after time t)."""
    d = np.asarray(durations, dtype=np.float64)
    e = np.asarray(events, dtype=bool)
    if d.size != e.size:
        raise ValueError("durations and events must have the same length")
    if d.size and (np.isnan(d).any() or (d < 0).any()):
        raise ValueError("durations must be non-negative and not NaN")
    times = np.unique(d)
    n_total = d.size
    rows = []
    survival = 1.0
    removed = 0
    for t in times:
        at_t = d == t
        n_event = int((at_t & e).sum())
        n_cens = int((at_t & ~e).sum())
        at_risk = n_total - removed
        if n_event:
            survival *= 1.0 - n_event / at_risk
        rows.append((t, at_risk, n_event, n_cens, survival))
        removed += n_event + n_cens
    return pd.DataFrame(rows, columns=["time", "at_risk", "events", "censored", "survival"])


def survival_at(km: pd.DataFrame, t: float) -> float:
    """S(t): probability of no event by time t (inclusive)."""
    past = km[km["time"] <= t]
    return 1.0 if past.empty else float(past["survival"].iloc[-1])


def quantile_time(km: pd.DataFrame, p: float) -> float | None:
    """Smallest time with S(t) <= 1 - p (the p-quantile of event time); None if never reached."""
    hit = km[km["survival"] <= 1.0 - p + 1e-12]
    return None if hit.empty else float(hit["time"].iloc[0])
