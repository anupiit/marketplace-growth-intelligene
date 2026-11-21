"""Data validation (Phase 3): typed Arrow reads, checksums, pandera schemas, relational,
temporal, financial, review and attribution rules. The machine-readable report gates loading."""

from mgip.validation.validator import ValidationResult, validate_run, write_report

__all__ = ["ValidationResult", "validate_run", "write_report"]
