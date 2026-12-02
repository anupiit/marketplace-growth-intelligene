-- =============================================================================================
-- Power BI presentation view (Phase 6). mart.agg_customer_profile + purchase DATES computed here.
-- GRAIN: buyer (same rows as agg_customer_profile). No new definitions.
--
-- first/last_occasion_ts are TIMESTAMPTZ. Power BI's PostgreSQL connector exposes TIMESTAMPTZ as a
-- zone-less datetime (older Npgsql versions even shift it to the PC's local time), so converting
-- in Power Query is either an error (DateTimeZone functions on a datetime) or a local-time date.
-- The mart defines every date in UTC (e.g. fct_purchase_occasions.occasion_date =
-- (occasion_ts AT TIME ZONE 'UTC')::date), so the dates are computed here, identically, and Power BI
-- imports plain DATE columns: no timestamp conversion happens in M.
-- =============================================================================================
DROP VIEW IF EXISTS mart.bi_customer_profile CASCADE;
CREATE VIEW mart.bi_customer_profile AS
SELECT
    p.*,
    (p.first_occasion_ts AT TIME ZONE 'UTC')::date AS first_purchase_date,
    (p.last_occasion_ts AT TIME ZONE 'UTC')::date  AS last_purchase_date
FROM mart.agg_customer_profile p;
