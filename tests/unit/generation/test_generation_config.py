from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from mgip.exceptions import ConfigError
from mgip.generation.config import DEFAULT_GENERATION_CONFIG_PATH, load_generation_config


@pytest.fixture
def raw() -> dict:  # type: ignore[type-arg]
    with DEFAULT_GENERATION_CONFIG_PATH.open(encoding="utf-8") as fh:
        return yaml.safe_load(fh)  # type: ignore[no-any-return]


def write(tmp_path: Path, data: dict) -> Path:  # type: ignore[type-arg]
    p = tmp_path / "gen.yaml"
    p.write_text(yaml.safe_dump(data), encoding="utf-8")
    return p


def test_config_loads_and_profiles_exist() -> None:
    cfg = load_generation_config()
    assert {"dev", "full"} <= set(cfg.profiles)


def test_dev_profile_is_about_ten_percent_of_full() -> None:
    cfg = load_generation_config()
    dev, full = cfg.profile("dev"), cfg.profile("full")
    for field in ("target_orders", "customers", "sellers", "products"):
        ratio = getattr(dev, field) / getattr(full, field)
        assert 0.08 <= ratio <= 0.15, (field, ratio)


def test_full_profile_volumes_match_requirements() -> None:
    full = load_generation_config().profile("full")
    assert full.target_orders == 100_000
    assert (full.customers, full.sellers, full.products) == (35_000, 1_200, 8_000)


def test_unknown_profile_raises() -> None:
    with pytest.raises(ConfigError, match="Unknown profile"):
        load_generation_config().profile("huge")


def test_invalid_distribution_rejected(tmp_path: Path, raw: dict) -> None:  # type: ignore[type-arg]
    raw["assumptions"]["payments"]["methods"]["credit_card"] = 0.9
    with pytest.raises(ConfigError, match=r"sum to 1\.0"):
        load_generation_config(write(tmp_path, raw))


def test_unknown_key_rejected(tmp_path: Path, raw: dict) -> None:  # type: ignore[type-arg]
    raw["assumptions"]["orders"]["surprise"] = 1
    with pytest.raises(ConfigError, match="surprise"):
        load_generation_config(write(tmp_path, raw))


def test_fingerprint_is_stable_and_sensitive(tmp_path: Path, raw: dict) -> None:  # type: ignore[type-arg]
    a = load_generation_config().fingerprint()
    assert a == load_generation_config(write(tmp_path, raw)).fingerprint()  # formatting-independent
    raw["assumptions"]["orders"]["tax_rate"] = 0.08
    assert load_generation_config(write(tmp_path, raw)).fingerprint() != a
