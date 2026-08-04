"""SQL over table artifacts, for questions retrieval cannot answer.

Retrieval finds text; it cannot compute. Aggregates ("average fee across
tenures"), superlatives ("which tenure pays most") and lookups in a table too
large to fit a context window are arithmetic over a column, not a similarity
match. This package answers those by running one validated, read-only SQL
statement against an ephemeral in-memory DuckDB relation built from a small
Parquet artifact written at ingest.

The computed rows are returned as grounded evidence — with the SQL attached — so
the existing generation prompt still writes the answer and the number's
provenance is auditable.
"""

from packages.table_query.agent import TableQueryAgent
from packages.table_query.artifacts import (
    TableArtifact,
    classify_columns,
    infer_primary_key,
    is_noise_column,
    render_rows,
    schema_description,
    write_artifact,
)
from packages.table_query.catalog import (
    SCHEMA_CONTENT_TYPE,
    CatalogEntry,
    find_queryable_tables,
)
from packages.table_query.engine import (
    RELATION_NAME,
    QueryResult,
    TableProfile,
    profile_table,
    result_to_markdown,
    run_table_query,
)
from packages.table_query.sql_guard import SqlNotAllowed, validate_sql

__all__ = [
    "CatalogEntry",
    "QueryResult",
    "RELATION_NAME",
    "SCHEMA_CONTENT_TYPE",
    "SqlNotAllowed",
    "TableArtifact",
    "TableProfile",
    "TableQueryAgent",
    "classify_columns",
    "infer_primary_key",
    "is_noise_column",
    "profile_table",
    "render_rows",
    "find_queryable_tables",
    "result_to_markdown",
    "run_table_query",
    "schema_description",
    "validate_sql",
    "write_artifact",
]
