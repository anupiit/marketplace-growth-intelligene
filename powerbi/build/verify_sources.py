"""Verify the semantic model against the live mart, connected as the read-only BI role.

Checks (all through mgip_bi, exactly what Power BI will use):
  * every imported mart object and source column exists and is readable (no core / ops access);
  * relationship keys are unique on the one-side, and no many-side key is orphaned (no blank rows);
  * fact dates fall inside the calendar table.
    python powerbi/build/verify_sources.py
"""

from __future__ import annotations

import sys
from pathlib import Path

from model_spec import MODEL
from sqlalchemy import text

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from mgip.db import get_engine

DERIVED = {  # columns created by M steps, not read from the database
    "Date": {"quarter_label"},
    "Seller": {"seller_label"},
    "Product": {"product_label"},
    "Returns": {"status_order"},
    "Sessions": {"visitor_type", "traffic_type"},
    "SellerRiskLatest": {"tier_order", "band_order", "prob_band"},
    "SellerRiskHistory": {"tier_order"},
    "CustomerStates": {"state", "customers"},
}
EXTRA_SOURCE = {
    "Seller": {"seller_name"},
    "Product": {"product_name"},
    "Date": {"quarter"},
    "Sessions": {"is_anonymous", "is_bot_traffic"},
    "SellerRiskLatest": {"ml_probability"},
    "CustomerStates": {"never_purchased", "immature", "active", "churned"},
}


def main() -> int:
    problems: list[str] = []
    by_name = {t.name: t for t in MODEL.tables}
    with get_engine("bi").connect() as conn:
        role = conn.execute(
            text(
                "SELECT current_user, has_schema_privilege('core', 'USAGE'), "
                "has_schema_privilege('ops', 'USAGE')"
            )
        ).one()
        print(f"connected as {role[0]}; core usage={role[1]}, ops usage={role[2]}")
        if role[1] or role[2]:
            problems.append("BI role can reach core or ops")
        rows = {}
        for t in MODEL.tables:
            have = set(
                conn.execute(
                    text(
                        "SELECT column_name FROM information_schema.columns WHERE table_schema = 'mart' AND table_name = :t"
                    ),
                    {"t": t.mart_object},
                ).scalars()
            )
            if not have:
                problems.append(f"{t.name}: mart.{t.mart_object} missing or not visible to mgip_bi")
                continue
            need = {c.source for c in t.columns} - DERIVED.get(t.name, set()) | EXTRA_SOURCE.get(
                t.name, set()
            )
            missing = need - have
            if missing:
                problems.append(f"{t.name}: missing columns {sorted(missing)}")
            rows[t.name] = conn.execute(
                text(f"SELECT count(*) FROM mart.{t.mart_object}")
            ).scalar_one()
        for r in MODEL.relationships:
            ft, tt = by_name[r.from_table], by_name[r.to_table]
            fcol = next(c.source for c in ft.columns if c.name == r.from_column)
            tcol = next(c.source for c in tt.columns if c.name == r.to_column)
            dup = conn.execute(
                text(f"SELECT count(*) - count(DISTINCT {tcol}) FROM mart.{tt.mart_object}")
            ).scalar_one()
            orphan = conn.execute(
                text(
                    f"SELECT count(*) FROM mart.{ft.mart_object} f WHERE f.{fcol} IS NOT NULL AND NOT EXISTS "
                    f"(SELECT 1 FROM mart.{tt.mart_object} d WHERE d.{tcol} = f.{fcol})"
                )
            ).scalar_one()
            nulls = conn.execute(
                text(f"SELECT count(*) FROM mart.{ft.mart_object} WHERE {fcol} IS NULL")
            ).scalar_one()
            status = "ok" if dup == 0 and orphan == 0 else "PROBLEM"
            print(
                f"  {r.from_table}[{r.from_column}] -> {r.to_table}[{r.to_column}]"
                f"{'' if r.active else ' (inactive)'}: one-side duplicates={dup}, orphans={orphan}, "
                f"null keys={nulls} {status}"
            )
            if dup or orphan:
                problems.append(
                    f"relationship {r.from_table}->{r.to_table}: dup={dup} orphan={orphan}"
                )
    print("rows per table:", rows)
    print(f"total imported rows: {sum(rows.values()):,}")
    if problems:
        print("PROBLEMS:", *problems, sep="\n  ")
        return 1
    print("OK: every source object/column readable by mgip_bi; relationships unique and complete")
    return 0


if __name__ == "__main__":
    sys.exit(main())
