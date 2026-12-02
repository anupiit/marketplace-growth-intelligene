"""Phase 9: marketplace intelligence over verified evidence (9B: deterministic insight engine).

The package never connects to a database, never builds SQL and never calls a language model.
It receives Phase 7C template results (fetched by an injected runner through the approved
pipeline), computes evidence with the Phase 7D operations into its OWN evidence bundle, and judges
that evidence against versioned materiality thresholds.
"""
