-- =============================================================================================
-- DOWN for 006_agent_allowlist.sql (never applied automatically). Run as mgip_app, in a
-- transaction, ONLY together with a return to pre-Phase-7B code: with Phase 7B code, the next
-- `mgip transform` re-applies the allowlist (deny by default) and `mgip load` re-applies 006.
--
-- Restores the Phase 1-6 privilege model: mgip_agent reads every mart object (present and future)
-- through default privileges, exactly like mgip_bi. This WIDENS agent access; it re-exposes
-- customer identifiers, run parameters and the ML registry to the agent role.
-- =============================================================================================
DO $$
DECLARE
    agent TEXT := coalesce(nullif(current_setting('mgip.agent_role', true), ''), 'mgip_agent');
BEGIN
    EXECUTE 'ALTER DEFAULT PRIVILEGES FOR ROLE ' || quote_ident(current_user)
         || ' IN SCHEMA mart GRANT SELECT ON TABLES TO ' || quote_ident(agent);
    EXECUTE 'GRANT SELECT ON ALL TABLES IN SCHEMA mart TO ' || quote_ident(agent);
END
$$;

DROP TABLE IF EXISTS ops.agent_grants;
DELETE FROM ops.schema_migrations WHERE version = 'agent-1-allowlist';
