"""Database access: per-role engines, ordered SQL file runner, bulk COPY helpers.

Phase 1 provides the engine factory. The SQL runner and COPY loader arrive in Phase 3.
"""

from mgip.db.engine import get_engine

__all__ = ["get_engine"]
