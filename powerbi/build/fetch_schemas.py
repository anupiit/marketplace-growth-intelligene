"""Download the official PBIR/PBIP JSON schemas (and everything they $ref) for offline validation.

Source: github.com/microsoft/json-schemas (public). Run once; files land in powerbi/build/schemas/.
    python powerbi/build/fetch_schemas.py
"""

from __future__ import annotations

import json
import posixpath
import re
import sys
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUT = HERE / "schemas"
WEB = "https://developer.microsoft.com/json-schemas/"
RAW = "https://raw.githubusercontent.com/microsoft/json-schemas/main/"
ROOTS = [
    "fabric/item/report/definitionProperties/2.0.0/schema.json",
    "fabric/item/semanticModel/definitionProperties/1.0.0/schema.json",
    "fabric/item/report/definition/versionMetadata/1.0.0/schema.json",
    "fabric/item/report/definition/report/2.0.0/schema.json",
    "fabric/item/report/definition/pagesMetadata/1.0.0/schema.json",
    "fabric/item/report/definition/page/2.0.0/schema.json",
    "fabric/item/report/definition/visualContainer/2.1.0/schema.json",
]
REF = re.compile(r'"\$ref"\s*:\s*"([^"#]+)')  # absolute or relative; same-file "#/..." skipped


def fetch(rel: str, seen: set[str]) -> None:
    if rel in seen:
        return
    seen.add(rel)
    target = OUT / rel
    if not target.is_file():
        with urllib.request.urlopen(RAW + rel, timeout=30) as resp:  # noqa: S310 (fixed https host)
            body = resp.read().decode("utf-8")
        json.loads(body)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(body, encoding="utf-8")
    for ref in REF.findall(target.read_text(encoding="utf-8")):
        if ref.startswith(WEB):
            fetch(ref.removeprefix(WEB), seen)
        elif not ref.startswith(("http:", "https:")):
            fetch(posixpath.normpath(posixpath.join(posixpath.dirname(rel), ref)), seen)


def main() -> int:
    seen: set[str] = set()
    for rel in ROOTS:
        fetch(rel, seen)
    print(f"{len(seen)} schema files in {OUT}")
    for rel in sorted(seen):
        print("  ", rel)
    return 0


if __name__ == "__main__":
    sys.exit(main())
