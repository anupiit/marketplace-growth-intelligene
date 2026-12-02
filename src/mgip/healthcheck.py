"""Environment verification for Phase 1.

Checks that settings load, every DB role can connect, expected schemas exist, and the
read-only roles really are read-only.

Run:  python -m mgip.healthcheck
"""

from __future__ import annotations

import logging
import sys

from sqlalchemy import text
from sqlalchemy.exc import DBAPIError, SQLAlchemyError

from mgip.agent.semantic.catalog import load_semantic_layer
from mgip.config import get_settings, setup_logging
from mgip.config.settings import DbRole
from mgip.db import get_engine
from mgip.exceptions import ConfigError

log = logging.getLogger("mgip.healthcheck")

EXPECTED_SCHEMAS = ("core", "mart", "ops")


def _check_connect(role: DbRole) -> bool:
    try:
        with get_engine(role).connect() as conn:
            user = conn.execute(text("SELECT current_user")).scalar_one()
            ro = conn.execute(text("SHOW transaction_read_only")).scalar_one()
        log.info("connect [%s] OK: user=%s read_only=%s", role, user, ro)
        return True
    except SQLAlchemyError as exc:
        log.error("connect [%s] FAILED: %s", role, exc.__class__.__name__)
        log.debug("details", exc_info=True)
        return False


def _check_schemas() -> bool:
    with get_engine("app").connect() as conn:
        found = set(
            conn.execute(
                text(
                    "SELECT schema_name FROM information_schema.schemata "
                    "WHERE schema_name = ANY(:s)"
                ),
                {"s": list(EXPECTED_SCHEMAS)},
            ).scalars()
        )
    missing = set(EXPECTED_SCHEMAS) - found
    if missing:
        log.error("schemas missing: %s", sorted(missing))
        return False
    log.info("schemas OK: %s", ", ".join(EXPECTED_SCHEMAS))
    return True


def _check_read_only(role: DbRole) -> bool:
    """A read-only role must fail to create a table in mart."""
    try:
        with get_engine(role).connect() as conn:
            conn.execute(text("CREATE TABLE mart.__healthcheck_probe (x int)"))
            conn.rollback()
    except DBAPIError:
        log.info("read-only [%s] OK: write was rejected", role)
        return True
    log.error("read-only [%s] FAILED: role was able to create a table", role)
    return False


def _check_agent_allowlist() -> bool:
    """Phase 7B: the agent reads the allowlisted context view but not the run parameters."""
    with get_engine("app").connect() as conn:
        built = conn.execute(text("SELECT to_regclass('mart.agent_dataset_info')")).scalar_one()
    if built is None:
        log.warning("agent allowlist: mart not built yet (run `mgip transform`); skipped")
        return True
    try:
        with get_engine("agent").connect() as conn:
            conn.execute(text("SELECT count(*) FROM mart.agent_dataset_info")).scalar_one()
    except DBAPIError:
        log.error("agent allowlist FAILED: agent cannot read mart.agent_dataset_info")
        return False
    try:
        with get_engine("agent").connect() as conn:
            conn.execute(text("SELECT count(*) FROM mart.kpi_params")).scalar_one()
    except DBAPIError:
        log.info("agent allowlist OK: allowlisted view readable, mart.kpi_params denied")
        return True
    log.error("agent allowlist FAILED: agent can read mart.kpi_params")
    return False


def _check_semantic_layer() -> bool:
    """Phase 7C: the business catalog and query templates load and agree with the KPI catalog."""
    try:
        layer = load_semantic_layer()
    except ConfigError as exc:
        log.error("semantic layer FAILED: %s", exc)
        return False
    log.info(
        "semantic layer OK: %d KPIs, %d query templates", len(layer.kpi_ids), len(layer.templates)
    )
    return True


def run() -> bool:
    settings = get_settings()
    log.info(
        "settings OK: env=%s db=%s@%s:%s llm=%s/%s",
        settings.app_env,
        settings.postgres_db,
        settings.postgres_host,
        settings.postgres_port,
        settings.llm_provider,
        settings.llm_model,
    )
    roles: tuple[DbRole, ...] = ("app", "bi", "agent")
    if not all([_check_connect(r) for r in roles]):
        return False
    results = [
        _check_schemas(),
        _check_read_only("bi"),
        _check_read_only("agent"),
        _check_agent_allowlist(),
        _check_semantic_layer(),
    ]
    try:
        settings.require_llm_credentials()
        log.info("llm credentials OK for provider=%s", settings.llm_provider)
    except ConfigError as exc:
        # Not fatal: the agent is only needed in Phase 7.
        log.warning("llm credentials not configured yet: %s", exc)
    return all(results)


def main() -> None:
    try:
        settings = get_settings()
    except ConfigError as exc:
        setup_logging()
        log.error("%s", exc)
        sys.exit(2)
    setup_logging(settings.log_level, settings.log_format)
    ok = run()
    log.info("healthcheck %s", "PASSED" if ok else "FAILED")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
