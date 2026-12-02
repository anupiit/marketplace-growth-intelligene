"""Phase 7G hardening: audit-log rotation, app cache expiry, UI error-detail and network settings."""

from __future__ import annotations

import json
import subprocess
import sys
import tomllib
from pathlib import Path

from mgip.agent.audit import AuditLog
from tests.unit.app.fakes import FakeRunner, fake_backend

ROOT = Path(__file__).resolve().parents[2]


def test_audit_log_rotates_and_keeps_a_bounded_number_of_backups(tmp_path: Path) -> None:
    log = AuditLog(tmp_path / "agent_audit.jsonl", max_bytes=300, backups=2)
    for i in range(40):
        log.write({"request_id": f"r{i}", "outcome": "answered", "note": "x" * 50})
    files = sorted(p.name for p in tmp_path.iterdir())
    assert files == ["agent_audit.jsonl", "agent_audit.jsonl.1", "agent_audit.jsonl.2"]
    assert all(p.stat().st_size < 600 for p in tmp_path.iterdir())
    last = json.loads((tmp_path / "agent_audit.jsonl").read_text(encoding="utf-8").splitlines()[-1])
    assert last["request_id"] == "r39"  # the newest record is never lost


def test_app_cache_expires_so_a_new_transform_is_picked_up() -> None:
    now = [0.0]
    run = FakeRunner()
    b = fake_backend(run)
    b._ttl, b._clock = 60.0, lambda: now[0]  # deterministic clock
    b.run("gmv.total", {})
    b.run("gmv.total", {})
    assert len(run.calls) == 1
    now[0] = 61.0
    b.run("gmv.total", {})
    assert len(run.calls) == 2  # re-read after expiry
    w1 = b.window()
    now[0] = 200.0
    assert b.window() == w1  # same data, refreshed after expiry without error


def test_streamlit_never_shows_error_details_and_listens_on_localhost() -> None:
    cfg = tomllib.loads((ROOT / ".streamlit" / "config.toml").read_text(encoding="utf-8"))
    assert cfg["client"]["showErrorDetails"] == "none"
    assert cfg["server"]["address"] == "127.0.0.1"


def test_postgres_is_published_on_localhost_only() -> None:
    compose = (ROOT / "docker-compose.yml").read_text(encoding="utf-8")
    # both loopback families: "localhost" may resolve to ::1 first (IPv4-only binding made every new
    # connection wait for a timeout; measured 10-130 s in Phase 7G before this fix)
    assert '"127.0.0.1:${POSTGRES_PORT:-5432}:5432"' in compose
    assert '"[::1]:${POSTGRES_PORT:-5432}:5432"' in compose
    assert '- "${POSTGRES_PORT' not in compose and "0.0.0.0" not in compose  # noqa: S104


def test_missing_llm_key_fails_fast_without_importing_the_sdk() -> None:
    lines = [
        "import sys",
        "from mgip.config.settings import get_settings",
        "from mgip.agent.llm import get_gateway",
        "from mgip.exceptions import ConfigError",
        "s = get_settings().model_copy(update={'anthropic_api_key': None, 'llm_provider': 'anthropic'})",
        "try:",
        "    get_gateway(s)",
        "except ConfigError:",
        "    pass",
        "print('anthropic' in sys.modules)",
    ]
    out = subprocess.run(  # noqa: S603 (fixed interpreter and code)
        [sys.executable, "-c", chr(10).join(lines)], capture_output=True, text=True, check=True
    )
    assert out.stdout.strip() == "False"  # the 6 s SDK import is skipped when no key is set
