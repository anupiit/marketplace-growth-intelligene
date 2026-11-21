-- dim_date: one row per calendar day (UTC). The range covers every date any fact or dimension
-- references: earliest seller onboarding / product listing through the latest promised
-- delivery date or the snapshot, whichever is later.
DROP TABLE IF EXISTS mart.dim_date CASCADE;
CREATE TABLE mart.dim_date (
    date_key                  DATE      NOT NULL,
    year                      SMALLINT  NOT NULL,
    quarter                   SMALLINT  NOT NULL,
    month                     SMALLINT  NOT NULL,
    month_start               DATE      NOT NULL,
    month_name                TEXT      NOT NULL,
    iso_year                  SMALLINT  NOT NULL,
    iso_week                  SMALLINT  NOT NULL,
    week_start                DATE      NOT NULL,   -- ISO week (Monday)
    day_of_month              SMALLINT  NOT NULL,
    day_of_year               SMALLINT  NOT NULL,
    iso_day_of_week           SMALLINT  NOT NULL,   -- 1 = Monday .. 7 = Sunday
    day_name                  TEXT      NOT NULL,
    is_weekend                BOOLEAN   NOT NULL,
    is_month_end              BOOLEAN   NOT NULL,
    holiday_name              TEXT      NULL,       -- major US retail holidays (rule-based, no weekend shifting)
    is_holiday                BOOLEAN   NOT NULL,
    is_holiday_season         BOOLEAN   NOT NULL,   -- November and December
    is_in_observation_window  BOOLEAN   NOT NULL,   -- window_start_date <= date_key < snapshot_date
    CONSTRAINT pk_dim_date PRIMARY KEY (date_key),
    CONSTRAINT ck_dim_date_holiday CHECK (is_holiday = (holiday_name IS NOT NULL))
);

INSERT INTO mart.dim_date (
    date_key, year, quarter, month, month_start, month_name, iso_year, iso_week, week_start,
    day_of_month, day_of_year, iso_day_of_week, day_name, is_weekend, is_month_end,
    holiday_name, is_holiday, is_holiday_season, is_in_observation_window
)
WITH p AS (SELECT * FROM mart.kpi_params),
bounds AS (
    SELECT
        least(
            p.window_start_date,
            (SELECT min((signup_ts AT TIME ZONE 'UTC')::date) FROM core.customers),
            (SELECT min((onboarded_ts AT TIME ZONE 'UTC')::date) FROM core.sellers),
            (SELECT min((created_ts AT TIME ZONE 'UTC')::date) FROM core.products)
        ) AS lo,
        greatest(p.snapshot_date, (SELECT max(promised_delivery_date) FROM core.shipments)) AS hi
    FROM p
),
days AS (
    SELECT d::date AS d FROM bounds, generate_series(bounds.lo, bounds.hi, interval '1 day') AS d
),
attrs AS (
    SELECT
        d,
        EXTRACT(MONTH FROM d)::int AS m,
        EXTRACT(DAY FROM d)::int AS dom,
        EXTRACT(ISODOW FROM d)::int AS dow
    FROM days
)
SELECT
    a.d,
    EXTRACT(YEAR FROM a.d)::smallint,
    EXTRACT(QUARTER FROM a.d)::smallint,
    a.m::smallint,
    date_trunc('month', a.d)::date,
    to_char(a.d, 'FMMonth'),
    EXTRACT(ISOYEAR FROM a.d)::smallint,
    EXTRACT(WEEK FROM a.d)::smallint,
    date_trunc('week', a.d)::date,
    a.dom::smallint,
    EXTRACT(DOY FROM a.d)::smallint,
    a.dow::smallint,
    to_char(a.d, 'FMDay'),
    a.dow IN (6, 7),
    a.d = (date_trunc('month', a.d) + interval '1 month - 1 day')::date,
    h.name,
    h.name IS NOT NULL,
    a.m IN (11, 12),
    a.d >= p.window_start_date AND a.d < p.snapshot_date
FROM attrs a
CROSS JOIN p
CROSS JOIN LATERAL (
    SELECT CASE
        WHEN a.m = 1  AND a.dom = 1  THEN 'New Year''s Day'
        WHEN a.m = 5  AND a.dow = 1 AND a.dom >= 25 THEN 'Memorial Day'
        WHEN a.m = 7  AND a.dom = 4  THEN 'Independence Day'
        WHEN a.m = 9  AND a.dow = 1 AND a.dom <= 7 THEN 'Labor Day'
        WHEN a.m = 11 AND a.dow = 4 AND a.dom BETWEEN 22 AND 28 THEN 'Thanksgiving'
        WHEN a.m = 11 AND a.dow = 5 AND a.dom BETWEEN 23 AND 29 THEN 'Black Friday'
        -- Monday after Thanksgiving: the Thursday 4 days earlier is the 4th Thursday of November
        WHEN a.dow = 1 AND EXTRACT(MONTH FROM a.d - 4) = 11
             AND EXTRACT(DAY FROM a.d - 4) BETWEEN 22 AND 28 THEN 'Cyber Monday'
        WHEN a.m = 12 AND a.dom = 25 THEN 'Christmas Day'
    END AS name
) h;
