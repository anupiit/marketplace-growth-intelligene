"""Configuration: typed settings from env/.env and logging setup."""

from mgip.config.logging import setup_logging
from mgip.config.settings import Settings, get_settings

__all__ = ["Settings", "get_settings", "setup_logging"]
