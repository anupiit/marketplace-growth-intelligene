"""Calendar intensity model and vectorized timestamp sampling.

Times are carried internally as float64 *days since start_date 00:00 UTC*, which is
cheap and exact enough (float64 resolves well below a microsecond over 3 years). They
are converted to UTC microsecond timestamps only when DataFrames are built.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from mgip.generation.config import GeneratorConfig

US_PER_DAY = 86_400_000_000
MINUTE = 1.0 / 1440.0
HOUR = 1.0 / 24.0


@dataclass(frozen=True)
class Timeline:
    start: pd.Timestamp
    n_days: int  # the snapshot is at offset n_days (= end_date + 1 day, 00:00 UTC)
    intensity: np.ndarray  # relative activity per calendar day
    cum: np.ndarray  # cumulative intensity, length n_days + 1, cum[0] = 0
    hour_cdf: np.ndarray  # cumulative hour-of-day distribution, length 24

    @classmethod
    def from_config(cls, cfg: GeneratorConfig) -> Timeline:
        start = pd.Timestamp(cfg.time_window.start_date, tz="UTC")
        end_exclusive = pd.Timestamp(cfg.time_window.end_date, tz="UTC") + pd.Timedelta(days=1)
        days = pd.date_range(start, end_exclusive, freq="D", inclusive="left")
        demand = cfg.assumptions.demand
        offset = np.arange(len(days), dtype=np.float64)
        growth = (1.0 + demand.yearly_growth_rate) ** (offset / 365.25)
        weekly = np.asarray(demand.weekly_seasonality)[days.day_of_week.to_numpy()]
        monthly = np.asarray(demand.monthly_seasonality)[days.month.to_numpy() - 1]
        intensity = growth * weekly * monthly
        cum = np.concatenate([[0.0], np.cumsum(intensity)])
        hours = np.asarray(demand.hour_of_day_weights, dtype=np.float64)
        hour_cdf = np.cumsum(hours) / hours.sum()
        return cls(start, len(days), intensity, cum, hour_cdf)

    @property
    def snapshot(self) -> float:
        return float(self.n_days)

    def _cum_at(self, x: np.ndarray) -> np.ndarray:
        x = np.clip(x, 0.0, float(self.n_days))
        day = np.minimum(np.floor(x).astype(np.int64), self.n_days - 1)
        out: np.ndarray = self.cum[day] + (x - day) * self.intensity[day]
        return out

    def sample(
        self,
        rng: np.random.Generator,
        lo: np.ndarray | float,
        hi: np.ndarray | float,
        n: int | None = None,
    ) -> np.ndarray:
        """Sample times in [lo, hi] following daily seasonality and the hour-of-day profile.

        The day is drawn by inverting cumulative intensity between lo and hi. The time of
        day comes from the hour profile. Samples that fall outside [lo, hi] on the
        boundary days are redrawn uniformly within the bounds.
        """
        lo_a, hi_a = np.broadcast_arrays(
            np.asarray(lo, dtype=np.float64), np.asarray(hi, dtype=np.float64)
        )
        if lo_a.ndim == 0:
            size = 1 if n is None else n
            lo_a = np.full(size, float(lo_a))
            hi_a = np.full(size, float(hi_a))
        lo_a = np.clip(lo_a, 0.0, self.snapshot)
        hi_a = np.clip(hi_a, lo_a, self.snapshot)
        c_lo, c_hi = self._cum_at(lo_a), self._cum_at(hi_a)
        u = c_lo + rng.random(lo_a.size) * (c_hi - c_lo)
        day = np.clip(np.searchsorted(self.cum, u, side="right") - 1, 0, self.n_days - 1)
        hour = np.searchsorted(self.hour_cdf, rng.random(lo_a.size), side="right").clip(0, 23)
        t = day + (hour + rng.random(lo_a.size)) / 24.0
        bad = (t < lo_a) | (t > hi_a)
        if bad.any():
            t[bad] = lo_a[bad] + rng.random(int(bad.sum())) * (hi_a[bad] - lo_a[bad])
        out: np.ndarray = t
        return out

    def to_timestamps(self, days: np.ndarray) -> pd.Series:
        """Convert day offsets (NaN = missing) to a tz-aware UTC microsecond Series."""
        days = np.asarray(days, dtype=np.float64)
        missing = np.isnan(days)
        start_us = self.start.value // 1000
        us = (
            np.where(missing, 0, np.rint(np.nan_to_num(days) * US_PER_DAY)).astype(np.int64)
            + start_us
        )
        values = us.astype("datetime64[us]")
        values[missing] = np.datetime64("NaT", "us")
        return pd.Series(values).dt.tz_localize("UTC")

    def to_dates(self, day_offsets: np.ndarray) -> pd.Series:
        base = np.datetime64(self.start.date(), "D")
        return pd.Series(base + np.asarray(day_offsets, dtype=np.int64).astype("timedelta64[D]"))


def categorical(rng: np.random.Generator, dist: dict[str, float], n: int) -> np.ndarray:
    """Draw category labels from a {label: probability} mapping, returned as codes into labels."""
    probs = np.asarray(list(dist.values()), dtype=np.float64)
    return rng.choice(len(probs), size=n, p=probs / probs.sum())


def truncated_exponential(
    rng: np.random.Generator, mean: float, upper: float, n: int
) -> np.ndarray:
    """Exponential(mean) truncated to [0, upper] by inverse CDF (no rejection loop)."""
    u = rng.random(n)
    out: np.ndarray = -mean * np.log1p(-u * (1.0 - np.exp(-upper / mean)))
    return out


def weighted_prefix_sample(
    rng: np.random.Generator, sorted_times: np.ndarray, cum_weights: np.ndarray, at: np.ndarray
) -> np.ndarray:
    """For each time in `at`, sample an index among items with sorted_times <= at (weighted).

    `sorted_times` is ascending and `cum_weights` is its cumulative weight array with a
    leading 0 (length n + 1). Returns -1 where no item is available yet.
    """
    k = np.searchsorted(sorted_times, at, side="right")
    u = rng.random(at.size) * cum_weights[k]
    idx = np.searchsorted(cum_weights, u, side="right") - 1
    return np.where(k > 0, np.clip(idx, 0, len(sorted_times) - 1), -1)
