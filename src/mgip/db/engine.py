"""SQLAlchemy engine factory with one engine per database role.

The ``agent`` engine is hardened at the connection level (read-only transactions and
a statement timeout) on top of the role-level settings applied in PostgreSQL. This
is deliberate defense in depth.
"""

from __future__ import annotations

from functools import lru_cache

from sqlalchemy import Engine, create_engine

from mgip.config.settings import DbRole, get_settings


@lru_cache(maxsize=8)
def get_engine(role: DbRole = "app", database: str | None = None) -> Engine:
    """Cached engine per (role, database). ``database`` defaults to POSTGRES_DB."""
    settings = get_settings()
    connect_args: dict[str, object] = {"application_name": f"mgip-{role}", "connect_timeout": 10}
    if role in ("agent", "bi"):
        options = "-c default_transaction_read_only=on"
        if role == "agent":
            options += f" -c statement_timeout={settings.agent_statement_timeout_ms}"
        connect_args["options"] = options
    return create_engine(
        settings.database_url(role, database),
        pool_pre_ping=True,
        pool_size=5,
        max_overflow=5,
        connect_args=connect_args,
    )
