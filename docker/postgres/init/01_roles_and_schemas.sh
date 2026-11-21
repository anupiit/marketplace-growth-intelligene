#!/bin/sh
# Bootstraps roles, databases, schemas, and least-privilege grants.
# Executed by the official postgres image only when the data volume is empty.
# Re-run by recreating the volume:  docker compose down -v && docker compose up -d
#
# Two databases get identical schemas and grants:
#   $POSTGRES_DB       the analytical database
#   $POSTGRES_TEST_DB  used by integration tests (they truncate/reload core freely)
set -eu

# ---------------------------------------------------------------- roles (cluster-wide, once)
psql -v ON_ERROR_STOP=1 --username "$POSTGRES_USER" --dbname "$POSTGRES_DB" \
     -v app_user="$MGIP_APP_USER"     -v app_password="$MGIP_APP_PASSWORD" \
     -v bi_user="$MGIP_BI_USER"       -v bi_password="$MGIP_BI_PASSWORD" \
     -v agent_user="$MGIP_AGENT_USER" -v agent_password="$MGIP_AGENT_PASSWORD" \
     -v agent_timeout="${AGENT_STATEMENT_TIMEOUT_MS}ms" \
     -v test_db="$POSTGRES_TEST_DB" <<'EOSQL'
CREATE ROLE :"app_user"   LOGIN PASSWORD :'app_password';
CREATE ROLE :"bi_user"    LOGIN PASSWORD :'bi_password';
CREATE ROLE :"agent_user" LOGIN PASSWORD :'agent_password';

ALTER ROLE :"bi_user"    SET default_transaction_read_only = on;
ALTER ROLE :"bi_user"    SET search_path = mart;
ALTER ROLE :"agent_user" SET default_transaction_read_only = on;
ALTER ROLE :"agent_user" SET statement_timeout = :'agent_timeout';
ALTER ROLE :"agent_user" SET idle_in_transaction_session_timeout = '30s';
ALTER ROLE :"agent_user" SET search_path = mart;
ALTER ROLE :"app_user"   SET search_path = core, mart, ops;

CREATE DATABASE :"test_db";
EOSQL

# ---------------------------------------------------------------- per-database schemas and grants
init_database() {
  psql -v ON_ERROR_STOP=1 --username "$POSTGRES_USER" --dbname "$1" \
       -v db="$1" \
       -v app_user="$MGIP_APP_USER" -v bi_user="$MGIP_BI_USER" -v agent_user="$MGIP_AGENT_USER" <<'EOSQL'
REVOKE ALL ON DATABASE :"db" FROM PUBLIC;
GRANT CONNECT, TEMPORARY ON DATABASE :"db" TO :"app_user";
GRANT CONNECT ON DATABASE :"db" TO :"bi_user", :"agent_user";
REVOKE CREATE ON SCHEMA public FROM PUBLIC;

CREATE SCHEMA core AUTHORIZATION :"app_user";   -- normalized source of truth (no consumer access)
CREATE SCHEMA mart AUTHORIZATION :"app_user";   -- star schema for BI + agent (Phase 4)
CREATE SCHEMA ops  AUTHORIZATION :"app_user";   -- pipeline runs, DQ results (no consumer access)

-- Read-only consumers can see mart only. Objects the app role creates there later become readable.
GRANT USAGE ON SCHEMA mart TO :"bi_user", :"agent_user";
ALTER DEFAULT PRIVILEGES FOR ROLE :"app_user" IN SCHEMA mart
    GRANT SELECT ON TABLES TO :"bi_user", :"agent_user";
EOSQL
}

init_database "$POSTGRES_DB"
init_database "$POSTGRES_TEST_DB"

echo "mgip: roles, databases ($POSTGRES_DB, $POSTGRES_TEST_DB) and schemas initialized"
