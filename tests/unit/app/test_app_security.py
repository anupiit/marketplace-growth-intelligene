"""Phase 7F static security checks over the Streamlit app source (no runtime needed)."""

from __future__ import annotations

import ast
import re
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
APP = ROOT / "src" / "mgip" / "app"
FILES = sorted(p for p in APP.rglob("*.py") if "__pycache__" not in p.parts)


def imports(path: Path) -> list[str]:
    out = []
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(node, ast.Import):
            out += [a.name for a in node.names]
        elif isinstance(node, ast.ImportFrom) and node.module:
            out.append(node.module)
    return out


def test_ui_modules_never_touch_the_database_or_sql_layer() -> None:
    banned = ("sqlalchemy", "psycopg", "mgip.db", "mgip.agent.sql", "mgip.pipeline", "sqlglot")
    assert FILES
    for f in FILES:
        for name in imports(f):
            assert not name.startswith(banned), f"{f.relative_to(ROOT)} imports {name}"
    # the only path to data is the backend facade -> 7E runtime wiring (7C service, 7B executor)
    runtime_users = [
        f.name for f in FILES if "mgip.agent.graph.runtime" in f.read_text(encoding="utf-8")
    ]
    assert runtime_users == ["backend.py"]


def test_no_sql_text_core_ops_or_arbitrary_query_input() -> None:
    sql = re.compile(r"\b(SELECT|INSERT|UPDATE|DELETE|DROP|CREATE|ALTER|GRANT)\s+[\w*]", re.I)
    for f in FILES:
        text = f.read_text(encoding="utf-8")
        assert not sql.search(text), f"SQL-like text in {f.name}"
        for node in ast.walk(ast.parse(text)):  # schema references can only hide in strings
            if isinstance(node, ast.Constant) and isinstance(node.value, str):
                assert not re.search(
                    r"\b(core|ops|pg_catalog|information_schema)\.\w", node.value
                ), f.name
        assert not re.search(r"(?<![\w.])text\(", text) and ".execute(" not in text, f.name


def test_no_customer_level_fields_or_secrets_in_the_ui() -> None:
    for f in FILES:
        text = f.read_text(encoding="utf-8").lower()
        for field in (
            "customer_id",
            "resolved_customer_id",
            "session_id",
            "email",
            "phone",
            "address_line",
        ):
            assert field not in text, f"{field} in {f.name}"
        # the setting NAME may appear in a setup hint; values and connection strings never may
        for secret in (
            "sk-ant",
            "postgresql://",
            "password=",
            "api_key=",
            "bearer ",
            "get_secret_value",
        ):
            assert secret not in text, f"{secret} in {f.name}"


def test_html_is_only_ever_rendered_from_fixed_or_escaped_strings() -> None:
    for f in FILES:
        tree = ast.parse(f.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Call) and any(
                k.arg == "unsafe_allow_html" and getattr(k.value, "value", False) is True
                for k in node.keywords
            ):
                src = ast.get_source_segment(f.read_text(encoding="utf-8"), node) or ""
                # allowed: static CSS, the page subtitle, alias tags from the catalog, escaped disclaimer
                assert any(ok in src for ok in ("CSS", "mgip-subtle", "mgip-tag", "_esc(text)")), (
                    f.name,
                    src,
                )


def test_server_binds_to_localhost_only_and_no_auto_pages_folder() -> None:
    cfg = tomllib.loads((ROOT / ".streamlit" / "config.toml").read_text(encoding="utf-8"))
    assert cfg["server"]["address"] == "127.0.0.1"
    assert cfg["browser"]["gatherUsageStats"] is False
    assert not (APP / "pages").exists()  # Streamlit would auto-load a pages/ folder next to main.py
    assert "127.0.0.1" in (ROOT / "src" / "mgip" / "cli.py").read_text(encoding="utf-8")
