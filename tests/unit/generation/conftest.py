from __future__ import annotations

import pytest

from mgip.generation.config import Profile
from mgip.generation.generator import GeneratedDataset, generate
from mgip.generation.quality import QualityReport, run_quality_checks

SMALL_PROFILE = Profile(
    target_orders=1500, customers=600, sellers=40, products=300, target_session_conversion_rate=0.04
)


@pytest.fixture(scope="session")
def dev_dataset() -> GeneratedDataset:
    """The real DEV profile, generated once per test session."""
    return generate("dev", seed=42)


@pytest.fixture(scope="session")
def dev_report(dev_dataset: GeneratedDataset) -> QualityReport:
    return run_quality_checks(dev_dataset)


@pytest.fixture(scope="session")
def small_dataset() -> GeneratedDataset:
    return generate("dev", seed=7, profile=SMALL_PROFILE)
