-- =============================================================================================
-- Phase 7B: the only dataset context the AI analyst may read. A safe projection of
-- mart.kpi_params: which dataset/snapshot the mart describes, never fingerprints, run
-- parameters or ops data. mart.kpi_params itself is NOT granted to mgip_agent.
-- =============================================================================================
DROP VIEW IF EXISTS mart.agent_dataset_info CASCADE;
CREATE VIEW mart.agent_dataset_info AS
SELECT
    p.run_id                                        AS dataset_run_id,
    p.kpi_catalog_version,
    p.window_start_date,
    p.snapshot_date,
    p.snapshot_ts,
    p.built_at                                      AS mart_built_at,
    TRUE                                            AS is_synthetic,
    'All data is synthetic (generated for a portfolio project); it describes no real '
    || 'marketplace, customer or seller.'           AS data_note
FROM mart.kpi_params p;

COMMENT ON VIEW mart.agent_dataset_info IS
    'Phase 7B: dataset context for the AI analyst (safe projection of kpi_params; synthetic data).';
