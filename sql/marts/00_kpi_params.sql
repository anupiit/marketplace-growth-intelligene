-- =============================================================================================
-- Build parameters. Every business rule the mart uses comes from here. The Python transform fills
-- these tables from config/kpi_definitions.yaml (shared definitions + attribution),
-- config/seller_risk_rules.yaml, and the loaded run's manifest (snapshot = KPI "data end").
-- No threshold, reason list or window is hardcoded in the mart SQL.
-- =============================================================================================
DROP TABLE IF EXISTS mart.kpi_params CASCADE;
CREATE TABLE mart.kpi_params (
    singleton                          BOOLEAN      NOT NULL DEFAULT TRUE,
    run_id                             TEXT         NOT NULL,
    dataset_fingerprint                TEXT         NOT NULL,
    kpi_catalog_version                INTEGER      NOT NULL,
    window_start_date                  DATE         NOT NULL,
    snapshot_ts                        TIMESTAMPTZ  NOT NULL,   -- data end: nothing after it is observed
    snapshot_date                      DATE         NOT NULL,   -- UTC date of snapshot_ts
    attribution_window                 INTERVAL     NOT NULL,
    exclude_bot_sessions               BOOLEAN      NOT NULL,
    require_customer_match             BOOLEAN      NOT NULL,
    seller_handling_sla                INTERVAL     NOT NULL,
    return_window                      INTERVAL     NOT NULL,
    negative_review_max_rating         SMALLINT     NOT NULL,
    min_seller_lines_for_rate          INTEGER      NOT NULL,
    completed_return_statuses          TEXT[]       NOT NULL,
    seller_fault_cancellation_reasons  TEXT[]       NOT NULL,
    seller_fault_return_reasons        TEXT[]       NOT NULL,
    risk_window                        INTERVAL     NOT NULL,
    risk_min_lines                     INTEGER      NOT NULL,
    built_at                           TIMESTAMPTZ  NOT NULL DEFAULT now(),
    CONSTRAINT pk_kpi_params PRIMARY KEY (singleton),
    CONSTRAINT ck_kpi_params_singleton CHECK (singleton),
    CONSTRAINT ck_kpi_params_snapshot_date CHECK (snapshot_date = (snapshot_ts AT TIME ZONE 'UTC')::date)
);

DROP TABLE IF EXISTS mart.seller_risk_thresholds CASCADE;
CREATE TABLE mart.seller_risk_thresholds (
    metric     TEXT     NOT NULL,
    medium     NUMERIC  NOT NULL,
    high       NUMERIC  NOT NULL,
    direction  TEXT     NOT NULL,
    CONSTRAINT pk_seller_risk_thresholds PRIMARY KEY (metric),
    CONSTRAINT ck_srt_direction CHECK (direction IN ('higher_is_worse', 'lower_is_worse')),
    CONSTRAINT ck_srt_order CHECK ((direction = 'higher_is_worse' AND medium < high)
                                OR (direction = 'lower_is_worse' AND medium > high))
);
