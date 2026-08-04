"""Execute validated SQL against a table artifact in an ephemeral DuckDB relation.

Nothing is persisted by this module and no database file exists. Each call opens an
in-memory connection, registers the artifact as a single relation, runs one
validated ``SELECT``, and closes. The durable side of the feature is a small
Parquet file per table; the queryable structure is built and thrown away per
request.

The connection is opened with ``enable_external_access=false``. DuckDB refuses to
re-enable that while the database is running, so file reads, ``ATTACH``, ``COPY``
and ``INSTALL`` are impossible for the duration — which is why the data is loaded
by Python and registered, rather than read by the SQL itself.
"""

from __future__ import annotations

import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, List, Optional

import structlog

from packages.table_query.sql_guard import SqlNotAllowed, validate_sql

logger = structlog.get_logger(__name__)

# The single relation name exposed to generated SQL. Fixed so the prompt, the
# guard and the engine cannot disagree about what the table is called.
RELATION_NAME = "tbl"


@dataclass
class QueryResult:
    """Outcome of one table query."""

    columns: List[str] = field(default_factory=list)
    rows: List[List[Any]] = field(default_factory=list)
    sql: str = ""
    truncated: bool = False
    error: Optional[str] = None

    @property
    def ok(self) -> bool:
        return self.error is None

    @property
    def row_count(self) -> int:
        return len(self.rows)


@dataclass
class TableProfile:
    """What a table actually looks like to DuckDB, read at query time.

    The schema chunk written at ingest describes columns in *pandas* vocabulary
    (``str``, ``object``, ``decimal``), and omits identifier/timestamp columns from
    both its dtype listing and its sample rows. SQL is executed by DuckDB, so a
    model told a column is ``str`` still has to guess whether that means ``VARCHAR``
    — and comparing a ``VARCHAR`` to a bare number is a binder error, not a wrong
    answer. This profile is read from the artifact itself and names every column in
    the vocabulary the query must satisfy.
    """

    columns: List[tuple[str, str]] = field(default_factory=list)
    sample_columns: List[str] = field(default_factory=list)
    sample_rows: List[List[str]] = field(default_factory=list)
    row_count: int = 0
    error: Optional[str] = None

    @property
    def ok(self) -> bool:
        return self.error is None


def _sandboxed_connection(artifact_path: str) -> Any:
    """Open an in-memory DuckDB with the artifact registered as ``tbl``.

    One-way sandbox: DuckDB will not let ``enable_external_access`` be turned back
    on for the life of the connection, so the registered frame is the only data
    reachable from SQL.
    """
    import duckdb

    frame = _load_artifact(artifact_path)
    con = duckdb.connect(":memory:")
    try:
        con.execute("SET enable_external_access=false")
        con.register(RELATION_NAME, frame)
    except Exception:
        con.close()
        raise
    return con


def profile_table(artifact_path: str, *, limit: int = 3) -> TableProfile:
    """Describe a table artifact: DuckDB column types and a few sample rows.

    Used for two things that must agree — the SQL prompt and the Execution
    Inspector — so a reader sees exactly the evidence the model was given.

    Failures are returned rather than raised, matching :func:`run_table_query`:
    an unreadable table degrades the feature to ordinary retrieval instead of
    failing the whole query.

    Args:
        artifact_path: Parquet (or CSV) file holding the table.
        limit: How many sample rows to read.

    Returns:
        A :class:`TableProfile`; check ``ok`` before trusting its contents.
    """
    try:
        con = _sandboxed_connection(artifact_path)
    except Exception as exc:
        message = str(exc).splitlines()[0][:300]
        logger.warning("table_profile_failed", path=artifact_path, error=message)
        return TableProfile(error=message)

    try:
        described = con.execute(f"DESCRIBE SELECT * FROM {RELATION_NAME}").fetchall()
        columns = [(str(row[0]), str(row[1])) for row in described]

        cursor = con.execute(f"SELECT * FROM {RELATION_NAME} LIMIT {int(limit)}")
        sample_columns = [d[0] for d in (cursor.description or [])]
        sample_rows = [
            ["" if cell is None else str(cell) for cell in row] for row in cursor.fetchall()
        ]

        row_count = int(con.execute(f"SELECT count(*) FROM {RELATION_NAME}").fetchone()[0])
    except Exception as exc:
        message = str(exc).splitlines()[0][:300]
        logger.warning("table_profile_failed", path=artifact_path, error=message)
        return TableProfile(error=message)
    finally:
        con.close()

    return TableProfile(
        columns=columns,
        sample_columns=sample_columns,
        sample_rows=sample_rows,
        row_count=row_count,
    )


def _load_artifact(path: str) -> Any:
    """Read a table artifact into a DataFrame."""
    import pandas as pd

    suffix = Path(path).suffix.lower()
    if suffix == ".parquet":
        return pd.read_parquet(path)
    if suffix == ".csv":
        return pd.read_csv(path)
    raise ValueError(f"Unsupported table artifact type: {suffix}")


def run_table_query(
    artifact_path: str,
    sql: str,
    *,
    row_limit: Optional[int] = None,
    timeout_s: Optional[float] = None,
) -> QueryResult:
    """Validate and execute one read-only query against a table artifact.

    Args:
        artifact_path: Parquet (or CSV) file holding the table.
        sql: Model-generated statement. Validated before execution.
        row_limit: Maximum rows returned. Defaults to the ``TABLE_SQL_ROW_LIMIT``
            setting.
        timeout_s: Wall-clock budget. Defaults to ``TABLE_SQL_TIMEOUT_S``.

    Returns:
        A :class:`QueryResult`. Failures are returned rather than raised so the
        caller can fall back to ordinary retrieval instead of failing the query.
    """
    if row_limit is None or timeout_s is None:
        try:
            from packages.shared.config import get_settings

            table_settings = get_settings().table
            row_limit = row_limit if row_limit is not None else table_settings.sql_row_limit
            timeout_s = timeout_s if timeout_s is not None else table_settings.sql_timeout_s
        except Exception:
            row_limit = row_limit if row_limit is not None else 200
            timeout_s = timeout_s if timeout_s is not None else 10.0

    try:
        validated = validate_sql(sql, relation=RELATION_NAME)
    except SqlNotAllowed as exc:
        logger.warning("table_query_rejected", sql=sql[:400], reason=str(exc))
        return QueryResult(sql=sql, error=str(exc))

    try:
        con = _sandboxed_connection(artifact_path)
        # DuckDB has no statement_timeout setting (that is Postgres); the
        # supported way to bound a query is to interrupt the connection.
        watchdog = threading.Timer(max(0.1, float(timeout_s)), con.interrupt)
        watchdog.daemon = True
        try:
            logger.info("table_query_executing", sql=validated.sql[:400])
            watchdog.start()
            cursor = con.execute(validated.sql)
            columns = [d[0] for d in (cursor.description or [])]
            # Fetch one extra row to detect truncation without pulling the world.
            fetched = cursor.fetchmany(int(row_limit) + 1)
        finally:
            watchdog.cancel()
            con.close()
    except Exception as exc:
        message = str(exc).splitlines()[0][:300]
        logger.warning("table_query_failed", sql=validated.sql[:400], error=message)
        return QueryResult(sql=validated.sql, error=message)

    truncated = len(fetched) > int(row_limit)
    rows = [list(r) for r in fetched[: int(row_limit)]]
    return QueryResult(
        columns=columns, rows=rows, sql=validated.sql, truncated=truncated
    )


def result_to_markdown(result: QueryResult, *, max_rows: int = 50) -> str:
    """Render a result set as a markdown table for use as grounded evidence."""
    from packages.ingestion.utils.table_format import table_to_markdown

    if not result.ok:
        return ""
    if not result.columns:
        return ""
    grid: List[List[Any]] = [list(result.columns)]
    grid.extend(result.rows[:max_rows])
    markdown = table_to_markdown(grid)
    if result.truncated or len(result.rows) > max_rows:
        markdown += "\n(results truncated)"
    return markdown


