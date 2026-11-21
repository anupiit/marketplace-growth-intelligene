"""Arrow -> PostgreSQL: explicit type mapping and chunked COPY (no row-by-row INSERTs).

Arrow tables are serialized to CSV per record batch with PyArrow's C++ writer and streamed
into ``COPY ... FROM STDIN (FORMAT csv)``. Every non-NULL value is quoted and NULL is the
unquoted empty field, so empty strings and NULLs can't be confused. Decimals are written as
exact decimal text and timestamps as UTC wall time read under TimeZone=UTC. No value
ever goes through a Python float.
"""

from __future__ import annotations

import io
from collections.abc import Iterator
from dataclasses import dataclass

import pyarrow as pa
import pyarrow.csv as pa_csv
from psycopg import Connection, sql
from sqlalchemy import Engine, text

from mgip.exceptions import PipelineError
from mgip.generation.schema import TableSchema

DEFAULT_CHUNK_ROWS = 200_000
_CSV_OPTIONS = pa_csv.WriteOptions(
    include_header=False, quoting_style="all_valid", batch_size=65_536
)


@dataclass(frozen=True)
class PgColumn:
    name: str
    data_type: str  # information_schema.columns.data_type
    numeric_precision: int | None
    numeric_scale: int | None
    is_nullable: bool


_FIXED_MAPPING: tuple[tuple[str, set[str]], ...] = (
    ("int16", {"smallint", "integer", "bigint"}),  # integers may widen, never narrow
    ("int32", {"integer", "bigint"}),
    ("int64", {"bigint"}),
    ("bool", {"boolean"}),
    ("date32[day]", {"date"}),
    ("timestamp[us, tz=UTC]", {"timestamp with time zone"}),
    ("timestamp[us]", {"timestamp without time zone"}),
    ("string", {"text", "character", "character varying"}),
)


def compatible_pg_types(arrow_type: pa.DataType) -> set[str]:
    """Explicit Arrow -> PostgreSQL mapping. Integers may widen; everything else is exact."""
    if pa.types.is_decimal(arrow_type):
        return {"numeric"}  # precision/scale compared separately in check_type_mapping
    for arrow_name, pg_types in _FIXED_MAPPING:
        if str(arrow_type) == arrow_name:
            return set(pg_types)
    raise PipelineError(f"No PostgreSQL mapping for Arrow type {arrow_type}")


def fetch_pg_columns(engine: Engine, schema: str, table: str) -> list[PgColumn]:
    query = text(
        "SELECT column_name, data_type, numeric_precision, numeric_scale, is_nullable "
        "FROM information_schema.columns WHERE table_schema = :s AND table_name = :t "
        "ORDER BY ordinal_position"
    )
    with engine.connect() as conn:
        rows = conn.execute(query, {"s": schema, "t": table}).all()
    return [PgColumn(r[0], r[1], r[2], r[3], r[4] == "YES") for r in rows]


def check_type_mapping(contract: TableSchema, pg_columns: list[PgColumn]) -> list[str]:
    """Problems that would make the Arrow -> PG load lossy or wrong (empty list = compatible)."""
    problems: list[str] = []
    by_name = {c.name: c for c in pg_columns}
    if [c.name for c in pg_columns] != contract.column_names:
        problems.append(
            f"{contract.name}: PG columns {[c.name for c in pg_columns]} "
            f"!= contract {contract.column_names}"
        )
    for col in contract.columns:
        pg = by_name.get(col.name)
        if pg is None:
            continue
        allowed = compatible_pg_types(col.type)
        if pg.data_type not in allowed:
            problems.append(
                f"{contract.name}.{col.name}: {col.type} cannot load into {pg.data_type}"
            )
        if pa.types.is_decimal(col.type) and (pg.numeric_precision, pg.numeric_scale) != (
            col.type.precision,
            col.type.scale,
        ):
            problems.append(
                f"{contract.name}.{col.name}: {col.type} vs "
                f"numeric({pg.numeric_precision},{pg.numeric_scale})"
            )
        if pg.is_nullable != col.nullable:
            problems.append(
                f"{contract.name}.{col.name}: nullable={col.nullable} in contract "
                f"but {pg.is_nullable} in PG"
            )
    return problems


def utc_naive(table: pa.Table) -> pa.Table:
    """Cast tz-aware UTC timestamps to naive UTC wall time (values unchanged).

    PyArrow's per-value timezone formatting is ~20x slower than naive formatting. COPY runs
    with ``SET LOCAL TimeZone = 'UTC'``, so naive text is read back as the same UTC instant.
    Any non-UTC timezone is rejected rather than converted silently.
    """
    for i, f in enumerate(table.schema):
        if pa.types.is_timestamp(f.type) and f.type.tz is not None:
            if f.type.tz not in ("UTC", "+00:00", "Etc/UTC"):
                raise PipelineError(
                    f"{f.name}: only UTC timestamps can be loaded (got {f.type.tz})"
                )
            table = table.set_column(i, f.name, table.column(i).cast(pa.timestamp(f.type.unit)))
    return table


def csv_chunks(table: pa.Table, chunk_rows: int = DEFAULT_CHUNK_ROWS) -> Iterator[bytes]:
    for batch in utc_naive(table).to_batches(max_chunksize=chunk_rows):
        buf = io.BytesIO()
        pa_csv.write_csv(batch, buf, _CSV_OPTIONS)
        yield buf.getvalue()


def copy_arrow_table(
    conn: Connection[tuple[object, ...]],
    schema: str,
    table_name: str,
    table: pa.Table,
    chunk_rows: int = DEFAULT_CHUNK_ROWS,
) -> int:
    """COPY an Arrow table into schema.table on an open psycopg connection (caller owns the tx)."""
    statement = sql.SQL("COPY {}.{} ({}) FROM STDIN WITH (FORMAT csv)").format(
        sql.Identifier(schema),
        sql.Identifier(table_name),
        sql.SQL(", ").join(sql.Identifier(n) for n in table.column_names),
    )
    with conn.cursor() as cur:
        cur.execute("SET LOCAL TimeZone = 'UTC'")  # naive CSV timestamps are UTC (see utc_naive)
    with conn.cursor() as cur, cur.copy(statement) as copy:
        for chunk in csv_chunks(table, chunk_rows):
            copy.write(chunk)
    return int(table.num_rows)
