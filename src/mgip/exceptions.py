"""Project exception hierarchy. CLI entry points map these to non-zero exit codes."""


class MgipError(Exception):
    """Base class for all platform errors."""


class ConfigError(MgipError):
    """Missing or invalid configuration."""


class DataValidationError(MgipError):
    """Generated or loaded data violates a schema or business rule."""


class PipelineError(MgipError):
    """A load, transform, or quality step failed."""


class UnsafeSQLError(MgipError):
    """The SQL guard rejected an agent-generated query."""
