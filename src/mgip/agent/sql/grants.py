"""Apply the agent allowlist as PostgreSQL privileges (runs inside the transform transaction).

Deny by default: every privilege mgip_agent holds on mart objects is revoked, then exactly the
allowlisted objects (whole-object SELECT) and columns (column-level SELECT) are granted. The step
fails closed - the whole transform rolls back - when an allowlisted object or column does not
exist, or when a whole-object grant would expose a forbidden column. What was granted is recorded
in ops.agent_grants; mart assertion 26_agent_privileges compares it with the live privileges.
"""

from __future__ import annotations

import hashlib
import logging
from dataclasses import dataclass

from sqlalchemy import Connection, text

from mgip.agent.sql.policy import DEFAULT_PATH, IDENTIFIER, Allowlist, load_allowlist
from mgip.exceptions import PipelineError

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class GrantSummary:
    grantee: str
    objects: int
    column_scoped_objects: int
    columns: int


def _q(name: str) -> str:
    if not IDENTIFIER.match(name):  # names come from the validated allowlist / settings
        raise PipelineError(f"unsafe identifier {name!r}")
    return f'"{name}"'


def _relation_columns(conn: Connection, schema: str) -> dict[str, list[str]]:
    rows = conn.execute(
        text(
            "SELECT c.relname, a.attname FROM pg_class c "
            "JOIN pg_namespace n ON n.oid = c.relnamespace "
            "JOIN pg_attribute a ON a.attrelid = c.oid AND a.attnum > 0 AND NOT a.attisdropped "
            "WHERE n.nspname = :s AND c.relkind IN ('r', 'v', 'm', 'p', 'f') "
            "ORDER BY c.relname, a.attnum"
        ),
        {"s": schema},
    ).all()
    out: dict[str, list[str]] = {}
    for rel, col in rows:
        out.setdefault(rel, []).append(col)
    return out


def apply_agent_grants(
    conn: Connection, grantee: str, allow: Allowlist | None = None
) -> GrantSummary:
    """Revoke everything, grant the allowlist, record it. Caller owns the transaction."""
    allow = allow or load_allowlist()
    schema = allow.schema_
    role, sch = _q(grantee), _q(schema)
    if not conn.execute(text("SELECT 1 FROM pg_roles WHERE rolname = :r"), {"r": grantee}).first():
        raise PipelineError(f"agent role {grantee!r} does not exist")

    columns = _relation_columns(conn, schema)
    forbidden = set(allow.forbidden_columns)
    plan: list[tuple[str, str, list[str]]] = []  # (object, scope, columns)
    problems: list[str] = []
    for obj, spec in allow.objects.items():
        have = columns.get(obj)
        if have is None:
            problems.append(f"{obj}: object does not exist")
            continue
        if spec == "all":
            leaked = sorted(set(have) & forbidden)
            if leaked:
                problems.append(
                    f"{obj}: whole-object grant would expose forbidden columns {leaked}"
                )
                continue
            plan.append((obj, "object", have))
        else:
            missing = sorted(set(spec) - set(have))
            if missing:
                problems.append(f"{obj}: columns do not exist {missing}")
                continue
            plan.append((obj, "column", list(spec)))
    if problems:
        raise PipelineError("agent allowlist cannot be applied: " + "; ".join(problems))

    # 1. deny by default (a table-level REVOKE also removes column-level privileges)
    conn.exec_driver_sql(f"REVOKE ALL ON ALL TABLES IN SCHEMA {sch} FROM {role}")
    conn.exec_driver_sql(f"REVOKE ALL ON ALL SEQUENCES IN SCHEMA {sch} FROM {role}")
    # 2. grant exactly the allowlist
    for obj, scope, cols in plan:
        target = f"{sch}.{_q(obj)}"
        if scope == "object":
            conn.exec_driver_sql(f"GRANT SELECT ON {target} TO {role}")
        else:
            col_list = ", ".join(_q(c) for c in cols)
            conn.exec_driver_sql(f"GRANT SELECT ({col_list}) ON {target} TO {role}")
    # 3. record (read by assertion 26 and the permission audit)
    digest = hashlib.sha256(DEFAULT_PATH.read_bytes()).hexdigest() if DEFAULT_PATH.exists() else ""
    conn.execute(text("DELETE FROM ops.agent_grants WHERE grantee = :g"), {"g": grantee})
    rows = [
        {"g": grantee, "o": obj, "c": c, "s": scope, "v": allow.version, "h": digest}
        for obj, scope, cols in plan
        for c in cols
    ]
    conn.execute(
        text(
            "INSERT INTO ops.agent_grants (grantee, object_name, column_name, grant_scope, "
            "allowlist_version, allowlist_sha256) VALUES (:g, :o, :c, :s, :v, :h)"
        ),
        rows,
    )
    conn.execute(text("SELECT set_config('mgip.agent_role', :r, true)"), {"r": grantee})
    summary = GrantSummary(
        grantee=grantee,
        objects=len(plan),
        column_scoped_objects=sum(1 for _, s, _ in plan if s == "column"),
        columns=len(rows),
    )
    log.info("agent grants applied: %s", summary)
    return summary
