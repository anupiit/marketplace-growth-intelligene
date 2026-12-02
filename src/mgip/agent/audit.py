"""Append-only JSONL audit log of the AI analyst (Phase 7E): ``logs/agent_audit.jsonl``.

One record per request: correlation id, timestamps, outcome, intent, validated KPI and parameters,
template ids, evidence ids, verification result, fallback / refusal reason, provider and model,
latency and token usage.

Not recorded: the raw question (only its SHA-256 and length), result rows, API keys, authorization
headers or connection strings. Every string is passed through :func:`scrub`, which removes anything
that looks like a credential, as a second line of defence.
"""

from __future__ import annotations

import hashlib
import json
import re
import threading
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from mgip.config.settings import PROJECT_ROOT

DEFAULT_AUDIT_PATH = PROJECT_ROOT / "logs" / "agent_audit.jsonl"
SECRET_PATTERNS = (
    re.compile(r"sk-ant-[A-Za-z0-9_\-]{6,}"),
    re.compile(r"AIza[0-9A-Za-z_\-]{30,}"),  # Google API keys (Gemini, 7H)
    re.compile(r"(?i)x-goog-api-key\s*[:=]\s*\S+"),
    re.compile(r"(?i)\bbearer\s+[A-Za-z0-9._\-]{8,}"),
    re.compile(r"(?i)(x-api-key|api[_-]?key|authorization|password|passwd|secret)\s*[:=]\s*\S+"),
    re.compile(r"(?i)\b[a-z][a-z0-9+]*://[^\s:/@]+:[^\s@]+@"),  # user:password@ in URLs
)


def scrub(value: Any) -> Any:
    """Recursively redact credential-like substrings."""
    if isinstance(value, str):
        for pat in SECRET_PATTERNS:
            value = pat.sub("[REDACTED]", value)
        return value
    if isinstance(value, dict):
        return {str(k): scrub(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [scrub(v) for v in value]
    return value


def question_fingerprint(question: str) -> dict[str, Any]:
    return {
        "question_sha256": hashlib.sha256(question.encode()).hexdigest(),
        "question_chars": len(question),
    }


MAX_BYTES = 10 * 1024 * 1024  # rotate at 10 MB
BACKUPS = 5  # agent_audit.jsonl.1 .. .5; the oldest is dropped


class AuditLog:
    def __init__(
        self, path: Path = DEFAULT_AUDIT_PATH, *, max_bytes: int = MAX_BYTES, backups: int = BACKUPS
    ) -> None:
        self.path = path
        self.max_bytes = max_bytes
        self.backups = backups
        self._lock = threading.Lock()

    def _rotate(self) -> None:
        if not self.path.exists() or self.path.stat().st_size < self.max_bytes:
            return
        for i in range(self.backups, 0, -1):
            src = self.path if i == 1 else self.path.with_name(f"{self.path.name}.{i - 1}")
            dst = self.path.with_name(f"{self.path.name}.{i}")
            if src.exists():
                src.replace(dst)

    def write(self, record: dict[str, Any]) -> None:
        """Append one record. Raises OSError on failure; the caller decides how to report it."""
        line = json.dumps(
            {"ts": datetime.now(UTC).isoformat(), **scrub(record)}, default=str, sort_keys=True
        )
        with self._lock:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self._rotate()
            with self.path.open("a", encoding="utf-8") as fh:
                fh.write(line + "\n")
