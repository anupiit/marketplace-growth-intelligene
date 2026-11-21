-- =============================================================================================
-- Customer analytics parameters (Phase 5A). Filled by the transform from
-- config/customer_analytics.yaml. No threshold or segment rule is hardcoded in the customer SQL.
-- =============================================================================================
DROP TABLE IF EXISTS mart.customer_params CASCADE;
CREATE TABLE mart.customer_params (
    singleton                      BOOLEAN    NOT NULL DEFAULT TRUE,
    inactivity_horizon_days        INTEGER    NOT NULL,   -- H
    new_customer_window_days       INTEGER    NOT NULL,
    recency_band_max_days          INTEGER[]  NOT NULL,   -- 4 ascending edges -> scores 5..1
    frequency_score_min_occasions  INTEGER[]  NOT NULL,   -- 4 ascending edges -> scores 2..5
    monetary_quantiles             INTEGER    NOT NULL,
    asof_first_date                DATE       NOT NULL,   -- first as-of date (window start + 1 month)
    CONSTRAINT pk_customer_params PRIMARY KEY (singleton),
    CONSTRAINT ck_customer_params_singleton CHECK (singleton),
    CONSTRAINT ck_customer_params_bands CHECK (cardinality(recency_band_max_days) = 4
                                           AND cardinality(frequency_score_min_occasions) = 4)
);

-- Ordered segmentation rules: the lowest priority number that matches wins. NULL bound = unbounded.
DROP TABLE IF EXISTS mart.customer_segment_rules CASCADE;
CREATE TABLE mart.customer_segment_rules (
    priority          INTEGER  NOT NULL,
    segment           TEXT     NOT NULL,
    recency_days_min  INTEGER  NULL,
    recency_days_max  INTEGER  NULL,
    tenure_days_min   INTEGER  NULL,
    tenure_days_max   INTEGER  NULL,
    r_min             SMALLINT NULL,
    r_max             SMALLINT NULL,
    f_min             SMALLINT NULL,
    f_max             SMALLINT NULL,
    m_min             SMALLINT NULL,
    m_max             SMALLINT NULL,
    CONSTRAINT pk_customer_segment_rules PRIMARY KEY (priority)
);
