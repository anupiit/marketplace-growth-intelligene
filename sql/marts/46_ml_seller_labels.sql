-- =============================================================================================
-- ml_seller_risk_labels. GRAIN: seller x snapshot_date T (same rows as ml_seller_features).
-- FORWARD OUTCOMES ONLY, kept apart from the features so they can't be joined in by accident.
-- The outcome is read from the APPROVED rule tiers (seller_risk_rule_tiers) at the next
-- horizon_snapshots monthly snapshots after T; the policy is not re-implemented or changed.
--
--   state_at_t   : approved tier at T (population filter and rule baseline; never a feature)
--   outcome      : immature              T + horizon months is after the data-end snapshot
--                  positive              'high' at >= 1 horizon snapshot (observed entry/stay in high)
--                  negative              every horizon snapshot classified low/medium (strict,
--                                        approved default; negatives_require_all_classified)
--                  insufficient_outcome  no 'high', but >= 1 horizon snapshot insufficient_data
--   in_population: state_at_t in population_states (low/medium: not high, enough volume at T)
--   label        : 1/0 only for in_population AND outcome positive/negative; NULL otherwise.
--                  For the population, positive = a NEW transition into high risk.
-- =============================================================================================
DROP TABLE IF EXISTS mart.ml_seller_risk_labels CASCADE;
CREATE TABLE mart.ml_seller_risk_labels (
    seller_id             BIGINT    NOT NULL,
    snapshot_date         DATE      NOT NULL,
    state_at_t            TEXT      NOT NULL,
    horizon_end           DATE      NOT NULL,   -- T + horizon_snapshots months
    is_mature             BOOLEAN   NOT NULL,
    future_high           INTEGER   NULL,       -- horizon snapshots in 'high' (NULL if immature)
    future_classified     INTEGER   NULL,       -- horizon snapshots low/medium/high
    first_high_snapshot   DATE      NULL,
    outcome               TEXT      NOT NULL,
    in_population         BOOLEAN   NOT NULL,
    label                 SMALLINT  NULL,
    CONSTRAINT pk_ml_seller_risk_labels PRIMARY KEY (seller_id, snapshot_date),
    CONSTRAINT ck_msl_outcome CHECK (outcome IN ('immature', 'positive', 'negative', 'insufficient_outcome')),
    CONSTRAINT ck_msl_mature CHECK ((outcome = 'immature') = (NOT is_mature)
        AND (is_mature = (future_high IS NOT NULL))),
    CONSTRAINT ck_msl_label CHECK (
        (label IS NOT NULL) = (in_population AND outcome IN ('positive', 'negative'))
        AND (label IS NULL OR label = CASE WHEN outcome = 'positive' THEN 1 ELSE 0 END)),
    CONSTRAINT ck_msl_first_high CHECK ((first_high_snapshot IS NOT NULL) = (outcome = 'positive'))
);

INSERT INTO mart.ml_seller_risk_labels
WITH p AS (SELECT * FROM mart.kpi_params),
mp AS (SELECT * FROM mart.ml_params),
base AS (
    SELECT t.seller_id, t.snapshot_date, t.risk_tier,
           (t.snapshot_date + make_interval(months => mp.horizon_snapshots))::date AS horizon_end,
           (t.snapshot_date + make_interval(months => mp.horizon_snapshots))::date <= p.snapshot_date AS mature,
           t.risk_tier = ANY (mp.population_states) AS in_pop
    FROM mart.seller_risk_rule_tiers t CROSS JOIN p CROSS JOIN mp
),
fut AS (    -- the approved tier at T+1 .. T+horizon months
    SELECT b.seller_id, b.snapshot_date,
           count(*) FILTER (WHERE f.risk_tier = 'high') AS n_high,
           count(*) FILTER (WHERE f.risk_tier IN ('low', 'medium', 'high')) AS n_classified,
           min(f.snapshot_date) FILTER (WHERE f.risk_tier = 'high') AS first_high
    FROM base b
    CROSS JOIN mp
    CROSS JOIN LATERAL generate_series(1, mp.horizon_snapshots) AS k
    LEFT JOIN mart.seller_risk_rule_tiers f
           ON f.seller_id = b.seller_id
          AND f.snapshot_date = (b.snapshot_date + make_interval(months => k))::date
    WHERE b.mature
    GROUP BY b.seller_id, b.snapshot_date
),
o AS (
    SELECT b.*, f.n_high, f.n_classified, f.first_high,
           CASE WHEN NOT b.mature THEN 'immature'
                WHEN f.n_high > 0 THEN 'positive'
                WHEN f.n_classified = mp.horizon_snapshots
                  OR (NOT mp.negatives_require_all_classified AND f.n_classified > 0) THEN 'negative'
                ELSE 'insufficient_outcome' END AS outcome
    FROM base b CROSS JOIN mp
    LEFT JOIN fut f ON f.seller_id = b.seller_id AND f.snapshot_date = b.snapshot_date
)
SELECT seller_id, snapshot_date, risk_tier, horizon_end, mature,
       CASE WHEN mature THEN n_high END, CASE WHEN mature THEN n_classified END,
       first_high, outcome, in_pop,
       CASE WHEN in_pop AND outcome = 'positive' THEN 1 WHEN in_pop AND outcome = 'negative' THEN 0 END
FROM o;

ALTER TABLE mart.ml_seller_risk_labels
    ADD CONSTRAINT fk_msl_features FOREIGN KEY (seller_id, snapshot_date)
        REFERENCES mart.ml_seller_features (seller_id, snapshot_date);
