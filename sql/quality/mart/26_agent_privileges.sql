-- Phase 7B: mgip_agent can read EXACTLY the allowlisted mart objects/columns (ops.agent_grants,
-- written by the transform's grant step from config/agent_allowlist.yaml) and nothing else:
-- no write privilege, no core/ops access, no CREATE/TEMP, no role membership or elevated
-- attribute, no PUBLIC grant, no default privilege, no executable application function.
-- The forbidden column names below intentionally duplicate the YAML (independent check).
WITH agent AS (
    SELECT coalesce(nullif(current_setting('mgip.agent_role', true), ''),
                    (SELECT min(grantee) FROM ops.agent_grants), 'mgip_agent') AS r
), rels AS (
    SELECT c.oid, n.nspname, c.relname, c.relkind, c.relacl
    FROM pg_class c JOIN pg_namespace n ON n.oid = c.relnamespace
    WHERE n.nspname IN ('mart', 'core', 'ops', 'public')
      AND c.relkind IN ('r', 'v', 'm', 'p', 'f', 'S')
), cols AS (
    SELECT r.oid, r.nspname, r.relname, a.attname
    FROM rels r JOIN pg_attribute a ON a.attrelid = r.oid AND a.attnum > 0 AND NOT a.attisdropped
    WHERE r.relkind <> 'S'
), rec AS (
    SELECT g.object_name, g.column_name FROM ops.agent_grants g, agent WHERE g.grantee = agent.r
)
SELECT 'readable but not allowlisted' AS problem, c.nspname || '.' || c.relname || '.' || c.attname AS detail
FROM cols c, agent
WHERE has_column_privilege(agent.r, c.oid, c.attname, 'SELECT')
  AND NOT (c.nspname = 'mart'
           AND EXISTS (SELECT 1 FROM rec WHERE rec.object_name = c.relname AND rec.column_name = c.attname))
UNION ALL
SELECT 'allowlisted but not readable', rec.object_name || '.' || rec.column_name
FROM rec, agent
WHERE NOT EXISTS (SELECT 1 FROM cols c
                  WHERE c.nspname = 'mart' AND c.relname = rec.object_name AND c.attname = rec.column_name
                    AND has_column_privilege(agent.r, c.oid, c.attname, 'SELECT'))
UNION ALL
SELECT 'forbidden column readable', c.nspname || '.' || c.relname || '.' || c.attname
FROM cols c, agent
WHERE c.attname IN ('customer_id', 'resolved_customer_id', 'session_id', 'attributed_session_id',
                    'artifact_path', 'artifact_sha256', 'feature_set_id', 'dataset_fingerprint',
                    'seller_tier', 'training_run_id')
  AND has_column_privilege(agent.r, c.oid, c.attname, 'SELECT')
UNION ALL
SELECT 'non-SELECT privilege', r.nspname || '.' || r.relname
FROM rels r, agent
WHERE (r.relkind <> 'S'
       AND (has_table_privilege(agent.r, r.oid, 'INSERT, UPDATE, DELETE, TRUNCATE, REFERENCES, TRIGGER')
            OR has_any_column_privilege(agent.r, r.oid, 'INSERT, UPDATE, REFERENCES')))
   OR (r.relkind = 'S' AND has_sequence_privilege(agent.r, r.oid, 'USAGE, SELECT, UPDATE'))
UNION ALL
SELECT 'schema privilege', s.nspname
FROM pg_namespace s, agent
WHERE (s.nspname IN ('core', 'ops') AND has_schema_privilege(agent.r, s.oid, 'USAGE'))
   OR (s.nspname IN ('mart', 'core', 'ops', 'public') AND has_schema_privilege(agent.r, s.oid, 'CREATE'))
UNION ALL
SELECT 'database privilege', current_database()
FROM agent WHERE has_database_privilege(agent.r, current_database(), 'CREATE, TEMPORARY')
UNION ALL
SELECT 'role membership', m.roleid::regrole::text
FROM pg_auth_members m JOIN pg_roles r ON r.oid = m.member, agent WHERE r.rolname = agent.r
UNION ALL
SELECT 'elevated role attribute', p.rolname
FROM pg_roles p, agent
WHERE p.rolname = agent.r AND (p.rolsuper OR p.rolcreaterole OR p.rolcreatedb OR p.rolbypassrls OR p.rolreplication)
UNION ALL
SELECT 'PUBLIC grant', r.nspname || '.' || r.relname
FROM rels r, aclexplode(r.relacl) x WHERE x.grantee = 0
UNION ALL
SELECT 'default privilege for agent', d.defaclnamespace::regnamespace::text || ':' || d.defaclobjtype::text
FROM pg_default_acl d, aclexplode(d.defaclacl) x, agent
WHERE x.grantee = (SELECT oid FROM pg_roles WHERE rolname = agent.r)
UNION ALL
SELECT 'application function executable', n.nspname || '.' || p.proname
FROM pg_proc p JOIN pg_namespace n ON n.oid = p.pronamespace, agent
WHERE n.nspname IN ('mart', 'core', 'ops', 'public') AND has_function_privilege(agent.r, p.oid, 'EXECUTE')
UNION ALL
SELECT 'no agent grants recorded', agent.r FROM agent WHERE NOT EXISTS (SELECT 1 FROM rec)
