from __future__ import annotations

from decimal import Decimal

import pandas as pd
import pyarrow as pa
import pytest

from mgip.db.copy import PgColumn, check_type_mapping, compatible_pg_types, csv_chunks, utc_naive
from mgip.exceptions import PipelineError
from mgip.generation.schema import TABLES
from mgip.pipeline.monitoring import sanitize_error


def test_csv_serialization_is_copy_safe() -> None:
    t = pa.table(
        {
            "ts": pa.array(
                [pd.Timestamp("2024-03-01 10:00:00.123456", tz="UTC"), None],
                pa.timestamp("us", "UTC"),
            ),
            "money": pa.array([Decimal("12.30"), None], pa.decimal128(12, 2)),
            "text": pa.array(['a,"b"', ""]),
            "flag": pa.array([True, False]),
            "day": pa.array([19000, 19001], pa.date32()),
            "id": pa.array([1, None], pa.int64()),
        }
    )
    out = b"".join(csv_chunks(t))
    first, second = out.decode().splitlines()
    assert first == '"2024-03-01 10:00:00.123456","12.30","a,""b""","true","2022-01-08","1"'
    # NULL = unquoted empty; empty string = quoted empty (COPY csv distinguishes them)
    assert second == ',,"","false","2022-01-09",'


def test_non_utc_timestamps_are_rejected() -> None:
    t = pa.table({"ts": pa.array([0], pa.timestamp("us", "Europe/Berlin"))})
    with pytest.raises(PipelineError, match="only UTC"):
        utc_naive(t)


def test_utc_naive_keeps_instant() -> None:
    t = pa.table({"ts": pa.array([1_700_000_000_000_000], pa.timestamp("us", "UTC"))})
    assert utc_naive(t).column("ts")[0].value == 1_700_000_000_000_000


def test_type_mapping_explicit() -> None:
    assert compatible_pg_types(pa.int32()) == {"integer", "bigint"}
    assert compatible_pg_types(pa.int64()) == {"bigint"}
    assert compatible_pg_types(pa.timestamp("us", "UTC")) == {"timestamp with time zone"}
    assert compatible_pg_types(pa.decimal128(12, 2)) == {"numeric"}


def _pg_columns(table: str) -> list[PgColumn]:
    pg_type = {
        "int16": "smallint",
        "int32": "bigint",
        "int64": "bigint",
        "string": "text",
        "bool": "boolean",
        "date32[day]": "date",
        "timestamp[us, tz=UTC]": "timestamp with time zone",
    }
    cols = []
    for c in TABLES[table].columns:
        if pa.types.is_decimal(c.type):
            cols.append(PgColumn(c.name, "numeric", c.type.precision, c.type.scale, c.nullable))
        else:
            cols.append(PgColumn(c.name, pg_type[str(c.type)], None, None, c.nullable))
    return cols


def test_type_mapping_accepts_matching_ddl() -> None:
    for name in TABLES:
        assert check_type_mapping(TABLES[name], _pg_columns(name)) == [], name


def test_type_mapping_detects_lossy_targets() -> None:
    cols = _pg_columns("orders")
    cols = [
        PgColumn(c.name, "double precision", None, None, c.is_nullable)
        if c.name == "total_amount"
        else c
        for c in cols
    ]
    cols = [
        PgColumn(c.name, "integer", None, None, c.is_nullable) if c.name == "order_id" else c
        for c in cols
    ]
    cols = [
        PgColumn(c.name, c.data_type, None, None, False) if c.name == "session_id" else c
        for c in cols
    ]
    problems = " | ".join(check_type_mapping(TABLES["orders"], cols))
    assert (
        "total_amount" in problems and "order_id" in problems and "session_id: nullable" in problems
    )


def test_errors_are_sanitized() -> None:
    msg = "connection to postgresql+psycopg://mgip_app:s3cr3t@localhost:5433/db failed; password=hunter2"
    clean = sanitize_error(msg)
    assert "s3cr3t" not in clean and "hunter2" not in clean
    assert "mgip_app:***@" in clean
