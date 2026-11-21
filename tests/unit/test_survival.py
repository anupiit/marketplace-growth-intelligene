from __future__ import annotations

import numpy as np
import pytest

from mgip.analytics.customer.survival import kaplan_meier, quantile_time, survival_at


def test_hand_worked_example() -> None:
    # durations 1,2,2,3,4,5 ; events 1,1,0,1,0,1  (0 = censored)
    km = kaplan_meier(np.array([1, 2, 2, 3, 4, 5]), np.array([1, 1, 0, 1, 0, 1]))
    # t=1: 6 at risk, 1 event -> 5/6 ; t=2: 5 at risk, 1 event (+1 censored) -> 5/6*4/5 = 2/3
    # t=3: 3 at risk, 1 event -> 2/3*2/3 = 4/9 ; t=4: censored ; t=5: 1 at risk, 1 event -> 0
    assert km["at_risk"].tolist() == [6, 5, 3, 2, 1]
    assert km["survival"].tolist() == pytest.approx([5 / 6, 2 / 3, 4 / 9, 4 / 9, 0.0])
    assert survival_at(km, 0.5) == 1.0
    assert survival_at(km, 3.5) == pytest.approx(4 / 9)
    assert quantile_time(km, 0.5) == 3.0  # first time S <= 0.5


def test_all_censored_never_reaches_quantile() -> None:
    km = kaplan_meier(np.array([1.0, 2.0]), np.array([0, 0]))
    assert km["survival"].tolist() == [1.0, 1.0]
    assert quantile_time(km, 0.5) is None


def test_no_censoring_matches_empirical() -> None:
    d = np.arange(1, 11, dtype=float)
    km = kaplan_meier(d, np.ones(10, bool))
    assert survival_at(km, 5) == pytest.approx(0.5)
    assert quantile_time(km, 0.9) == 9.0


def test_invalid_input() -> None:
    with pytest.raises(ValueError, match="non-negative"):
        kaplan_meier(np.array([-1.0]), np.array([1]))
    with pytest.raises(ValueError, match="same length"):
        kaplan_meier(np.array([1.0]), np.array([1, 0]))
