from __future__ import annotations

from decimal import Decimal
from pathlib import Path

import numpy as np
import pytest
import yaml

from mgip.analytics.customer.config import (
    DEFAULT_PATH,
    SEGMENTS,
    CustomerAnalyticsConfig,
    load_customer_config,
    monetary_scores,
)
from mgip.exceptions import ConfigError


@pytest.fixture(scope="module")
def cfg() -> CustomerAnalyticsConfig:
    return load_customer_config()


@pytest.mark.parametrize(
    ("days", "score"),
    [(0, 5), (35, 5), (36, 4), (90, 4), (91, 3), (180, 3), (181, 2), (365, 2), (366, 1), (2000, 1)],
)
def test_recency_bands(cfg: CustomerAnalyticsConfig, days: int, score: int) -> None:
    assert cfg.recency_score(days) == score


@pytest.mark.parametrize(
    ("n", "score"), [(1, 1), (2, 2), (3, 3), (4, 3), (5, 4), (7, 4), (8, 5), (106, 5)]
)
def test_frequency_bands(cfg: CustomerAnalyticsConfig, n: int, score: int) -> None:
    assert cfg.frequency_score(n) == score


def test_monetary_quintiles_ties_and_nonpositive() -> None:
    v = [
        Decimal("0"),
        Decimal("-5.00"),
        Decimal("10"),
        Decimal("10"),
        Decimal("20"),
        Decimal("30"),
        Decimal("40"),
        Decimal("50"),
    ]
    s = monetary_scores(np.array(v, dtype=object), 5)
    assert s[0] == 1 and s[1] == 1  # value <= 0 -> 1
    assert s[2] == s[3] == 1  # tie shares the lowest rank
    # positives n = 6, rank_min: 10->1, 20->3, 30->4, 40->5, 50->6
    assert list(s[4:]) == [1 + (5 * 2) // 6, 1 + (5 * 3) // 6, 1 + (5 * 4) // 6, 1 + (5 * 5) // 6]
    assert s.min() >= 1 and s.max() <= 5


def test_monetary_all_equal_and_empty() -> None:
    assert monetary_scores(np.array([Decimal(7)] * 4, dtype=object), 5).tolist() == [1, 1, 1, 1]
    assert monetary_scores(np.array([], dtype=object), 5).tolist() == []


@pytest.mark.parametrize(
    ("recency", "tenure", "f", "m", "expected"),
    [
        (10, 30, 1, 5, "new"),  # first purchase < 90 days ago, whatever else
        (400, 500, 5, 5, "lost"),  # over a year inactive
        (200, 300, 2, 5, "lost"),  # 181-365 days inactive, low frequency
        (200, 300, 3, 1, "at_risk"),  # 181-365 days inactive, frequent before
        (20, 400, 4, 4, "champions"),
        (100, 400, 3, 1, "loyal"),
        (20, 400, 2, 5, "potential_loyalist"),
        (100, 400, 2, 5, "needs_attention"),
    ],
)
def test_segment_examples(
    cfg: CustomerAnalyticsConfig, recency: int, tenure: int, f: int, m: int, expected: str
) -> None:
    assert cfg.segment(recency, tenure, cfg.recency_score(recency), f, m) == expected


def test_every_buyer_gets_exactly_one_segment_and_all_reachable(
    cfg: CustomerAnalyticsConfig,
) -> None:
    counts = cfg.coverage_report()
    assert sum(counts.values()) > 0
    assert all(counts[s] > 0 for s in SEGMENTS), counts  # every segment is reachable


@pytest.mark.parametrize(
    ("recency", "tenure", "state"),
    [
        (10, 10, "immature"),
        (179, 179, "immature"),
        (180, 180, "active"),
        (181, 181, "observed_churned"),
        (180, 500, "active"),
        (181, 500, "observed_churned"),
    ],
)
def test_churn_state(cfg: CustomerAnalyticsConfig, recency: int, tenure: int, state: str) -> None:
    assert cfg.churn_state(recency, tenure) == state


def write(tmp_path: Path, data: dict) -> Path:  # type: ignore[type-arg]
    p = tmp_path / "c.yaml"
    p.write_text(yaml.safe_dump(data), encoding="utf-8")
    return p


def raw() -> dict:  # type: ignore[type-arg]
    return yaml.safe_load(DEFAULT_PATH.read_text(encoding="utf-8"))  # type: ignore[no-any-return]


@pytest.mark.parametrize(
    ("mutate", "message"),
    [
        (
            lambda d: d["rfm"].update(recency_band_max_days=[35, 30, 180, 365]),
            "strictly increasing",
        ),
        (lambda d: d["segments"].pop(), "catch-all"),
        (lambda d: d["segments"].insert(0, {"segment": "vip"}), "unknown segments"),
        (lambda d: d.update(new_customer_window_days=400), "must not exceed"),
    ],
)
def test_invalid_config_rejected(tmp_path: Path, mutate, message: str) -> None:  # type: ignore[no-untyped-def]
    d = raw()
    mutate(d)
    with pytest.raises(ConfigError, match=message):
        load_customer_config(write(tmp_path, d))
