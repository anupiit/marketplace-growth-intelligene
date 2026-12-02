"""Error taxonomy of the AI Business Analyst (docs/AI_ANALYST.md, "Outcomes and error codes").

Every error carries a stable code (audited) and a user-facing message that never contains SQL
driver output, connection details or secrets. Technical detail is kept separately, sanitized.
"""

from __future__ import annotations

from enum import StrEnum

from mgip.exceptions import MgipError


class ErrorCode(StrEnum):
    E_SQL_REJECTED = "E_SQL_REJECTED"
    E_DB_TIMEOUT = "E_DB_TIMEOUT"
    E_DB_PERMISSION = "E_DB_PERMISSION"
    E_DB_OTHER = "E_DB_OTHER"
    E_RESULT_TOO_LARGE = "E_RESULT_TOO_LARGE"
    E_SECURITY = "E_SECURITY"
    E_TEMPLATE_PARAM = "E_TEMPLATE_PARAM"  # Phase 7C: a template parameter is invalid
    E_UNSUPPORTED = "E_UNSUPPORTED"  # Phase 7C: KPI x breakdown/filter not approved
    E_ANALYSIS = "E_ANALYSIS"  # Phase 7D: an analysis the data or KPI definition does not support
    # Phase 7E: request handling and the LLM gateway
    E_INPUT = "E_INPUT"  # empty, overlong or unusable question
    E_AMBIGUOUS = "E_AMBIGUOUS"  # clarification needed
    E_SCOPE = "E_SCOPE"  # out of scope / unsupported request
    E_NO_DATA = "E_NO_DATA"  # a valid request with no matching data
    E_LLM_TIMEOUT = "E_LLM_TIMEOUT"
    E_LLM_RATE = "E_LLM_RATE"
    E_LLM_UNAVAILABLE = "E_LLM_UNAVAILABLE"  # connection errors, 5xx, overload
    E_LLM_AUTH = "E_LLM_AUTH"  # authentication / permission (permanent)
    E_LLM_REFUSAL = "E_LLM_REFUSAL"
    E_LLM_SCHEMA = "E_LLM_SCHEMA"  # malformed or invalid structured output
    E_LLM_CONFIG = "E_LLM_CONFIG"  # provider not configured / bad request (permanent)


USER_MESSAGES: dict[ErrorCode, str] = {
    ErrorCode.E_SQL_REJECTED: "The query was rejected by the safety rules.",
    ErrorCode.E_DB_TIMEOUT: "The query took too long and was stopped.",
    ErrorCode.E_DB_PERMISSION: "The query tried to read data the analyst is not allowed to access.",
    ErrorCode.E_DB_OTHER: "The database could not run the query.",
    ErrorCode.E_RESULT_TOO_LARGE: "The result is too large to analyse; please narrow the question.",
    ErrorCode.E_SECURITY: "The request was blocked by a security control.",
    ErrorCode.E_TEMPLATE_PARAM: "A parameter of the question is not valid for this metric.",
    ErrorCode.E_UNSUPPORTED: "This metric cannot be broken down or filtered that way.",
    ErrorCode.E_ANALYSIS: "This calculation is not supported for the data returned.",
    ErrorCode.E_INPUT: "Please enter a business question (up to 2,000 characters).",
    ErrorCode.E_AMBIGUOUS: "The question needs one more detail before it can be answered.",
    ErrorCode.E_SCOPE: "This question is outside what the analyst can answer from approved data.",
    ErrorCode.E_NO_DATA: "No data matches this question; this is not a value of zero.",
    ErrorCode.E_LLM_TIMEOUT: "The language model did not respond in time; no answer was produced.",
    ErrorCode.E_LLM_RATE: "The language model is busy (rate limited); please try again shortly.",
    ErrorCode.E_LLM_UNAVAILABLE: "The language model is unavailable; no answer was produced.",
    ErrorCode.E_LLM_AUTH: "The language model credentials were rejected (administrator action).",
    ErrorCode.E_LLM_REFUSAL: "The language model declined this request.",
    ErrorCode.E_LLM_SCHEMA: "The language model returned an unusable response; no answer given.",
    ErrorCode.E_LLM_CONFIG: "The language model is not configured correctly.",
}


class AgentError(MgipError):
    """Base error of the agent layer: a code, a safe user message and a sanitized detail."""

    def __init__(self, code: ErrorCode, detail: str = "") -> None:
        self.code = code
        self.user_message = USER_MESSAGES[code]
        self.detail = detail
        super().__init__(f"{code}: {detail}" if detail else str(code))


class SqlRejected(AgentError):  # noqa: N818  (domain name)
    def __init__(self, violations: list[tuple[str, str]]) -> None:
        self.violations = violations
        super().__init__(ErrorCode.E_SQL_REJECTED, "; ".join(f"{r}: {m}" for r, m in violations))
