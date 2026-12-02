-- =============================================================================================
-- Phase 7B (security, idempotent): restrict mgip_agent to an explicit allowlist. agent-1.
--
-- Until now the role bootstrap (docker/postgres/init/01_roles_and_schemas.sh) gave mgip_agent
-- SELECT on EVERY mart object, present and future, through default privileges. This migration
--   1. removes mgip_agent from those default privileges (new mart objects are no longer readable
--      by the agent; mgip_bi keeps its default SELECT unchanged),
--   2. revokes every existing privilege mgip_agent holds on mart tables, views and sequences,
--   3. creates ops.agent_grants, the record of what the transform's grant step granted.
-- The allowlisted grants themselves (config/agent_allowlist.yaml) are (re)applied by
-- `mgip transform` in the same transaction that rebuilds the mart (src/mgip/agent/sql/grants.py)
-- and checked by mart assertion 26_agent_privileges.
--
-- The agent role name comes from the session setting mgip.agent_role (set by apply_ddl from
-- MGIP_AGENT_USER). The DDL fails closed when that role does not exist.
-- No percent characters below: the file is executed through the psycopg driver.
-- =============================================================================================
DO $$
DECLARE
    agent TEXT := coalesce(nullif(current_setting('mgip.agent_role', true), ''), 'mgip_agent');
BEGIN
    IF NOT EXISTS (SELECT 1 FROM pg_roles WHERE rolname = agent) THEN
        RAISE EXCEPTION USING MESSAGE = 'agent role does not exist: ' || agent;
    END IF;
    EXECUTE 'ALTER DEFAULT PRIVILEGES FOR ROLE ' || quote_ident(current_user)
         || ' IN SCHEMA mart REVOKE ALL ON TABLES FROM ' || quote_ident(agent);
    EXECUTE 'ALTER DEFAULT PRIVILEGES FOR ROLE ' || quote_ident(current_user)
         || ' IN SCHEMA mart REVOKE ALL ON SEQUENCES FROM ' || quote_ident(agent);
    EXECUTE 'REVOKE ALL ON ALL TABLES IN SCHEMA mart FROM ' || quote_ident(agent);
    EXECUTE 'REVOKE ALL ON ALL SEQUENCES IN SCHEMA mart FROM ' || quote_ident(agent);
END
$$;

CREATE TABLE IF NOT EXISTS ops.agent_grants (
    grantee              TEXT          NOT NULL,
    object_name          TEXT          NOT NULL,   -- mart relation
    column_name          TEXT          NOT NULL,   -- every granted column (also for whole-object grants)
    grant_scope          TEXT          NOT NULL,   -- 'object' (GRANT SELECT ON) | 'column' (GRANT SELECT (cols))
    allowlist_version    INTEGER       NOT NULL,
    allowlist_sha256     TEXT          NOT NULL,
    granted_at           TIMESTAMPTZ   NOT NULL DEFAULT now(),
    CONSTRAINT pk_agent_grants PRIMARY KEY (grantee, object_name, column_name),
    CONSTRAINT ck_agent_grants_scope CHECK (grant_scope IN ('object', 'column'))
);

INSERT INTO ops.schema_migrations (version) VALUES ('agent-1-allowlist') ON CONFLICT DO NOTHING;
