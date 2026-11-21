from __future__ import annotations

import numpy as np
import pytest

from mgip.generation.config import load_generation_config
from mgip.generation.timeline import Timeline, truncated_exponential, weighted_prefix_sample


@pytest.fixture(scope="module")
def tl() -> Timeline:
    return Timeline.from_config(load_generation_config())


def test_snapshot_is_day_after_end(tl: Timeline) -> None:
    assert tl.n_days == 1096  # 2023-01-01 .. 2025-12-31 inclusive
    assert str((tl.start + np.timedelta64(tl.n_days, "D")).date()) == "2026-01-01"


def test_samples_respect_bounds(tl: Timeline) -> None:
    rng = np.random.default_rng(0)
    lo = rng.uniform(0, 1000, 50_000)
    hi = lo + rng.uniform(0, 5, 50_000)
    t = tl.sample(rng, lo, hi)
    assert np.all((t >= lo) & (t <= hi))


def test_sampling_is_deterministic(tl: Timeline) -> None:
    a = tl.sample(np.random.default_rng(1), 0.0, tl.snapshot, 1000)
    b = tl.sample(np.random.default_rng(1), 0.0, tl.snapshot, 1000)
    assert np.array_equal(a, b)


def test_seasonality_and_hour_profile_are_applied(tl: Timeline) -> None:
    t = tl.sample(np.random.default_rng(2), 0.0, 365.0, 200_000)  # 2023 only
    month = tl.to_timestamps(t).dt.month
    assert (month == 12).mean() > 1.5 * (month == 2).mean()  # Dec weight 1.45 vs Feb 0.80
    hour = np.floor((t % 1) * 24)
    assert (hour == 20).mean() > 4 * (hour == 4).mean()  # 1.7 vs 0.25


def test_timestamp_conversion_handles_missing(tl: Timeline) -> None:
    ts = tl.to_timestamps(np.array([0.0, np.nan, 0.5]))
    assert str(ts.dtype) == "datetime64[us, UTC]"
    assert ts.isna().tolist() == [False, True, False]
    assert ts.iloc[2].hour == 12


def test_truncated_exponential_bounds() -> None:
    x = truncated_exponential(np.random.default_rng(3), 7.0, 30.0, 100_000)
    assert x.min() >= 0 and x.max() <= 30.0


def test_weighted_prefix_sample_only_returns_eligible() -> None:
    times = np.array([1.0, 2.0, 3.0])
    cum = np.array([0.0, 1.0, 2.0, 3.0])
    at = np.array([0.5, 1.5, 2.5, 10.0] * 1000)
    idx = weighted_prefix_sample(np.random.default_rng(4), times, cum, at)
    assert np.all(idx[at < 1.0] == -1)
    assert np.all(times[idx[at >= 1.0]] <= at[at >= 1.0])
