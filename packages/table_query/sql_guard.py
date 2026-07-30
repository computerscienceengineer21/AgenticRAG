"""Validate model-generated SQL before it is executed.

This is the security boundary of the table query path: the statement being checked
was written by an LLM from an untrusted question. SQL was chosen over generated
Python precisely so this check can exist — a declarative statement can be parsed
and classified, whereas sandboxing arbitrary Python is not tractable.

Validation is belt-and-braces rather than the only defence. The engine also runs
with ``enable_external_access=false``, which DuckDB refuses to re-enable once the
database is running, so file reads, ``ATTACH``, ``COPY`` and ``INSTALL`` fail at
the engine level too. This module exists so a rejected query is reported as a
clear refusal instead of a permission error, and so intent is blocked before
execution rather than during it.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Iterable, Optional, Sequence

# Only reading is ever legitimate here.
_ALLOWED_STATEMENT_TYPES = {"SELECT"}

# Functions that reach outside the registered relation. The engine registers the
# data itself, so a valid query never needs to name a path.
_FORBIDDEN_FUNCTIONS = (
    "read_csv",
    "read_csv_auto",
    "read_parquet",
    "read_json",
    "read_json_auto",
    "read_text",
    "read_blob",
    "read_ndjson",
    "glob",
    "sniff_csv",
    "parquet_scan",
    "csv_scan",
    "iceberg_scan",
    "delta_scan",
    "postgres_scan",
    "sqlite_scan",
    "mysql_scan",
)

# Statement-level keywords that must never appear, checked textually as well as
# structurally so a construct smuggled into a subquery is still caught.
_FORBIDDEN_KEYWORDS = (
    "attach",
    "detach",
    "copy",
    "install",
    "load",
    "export",
    "import",
    "pragma",
    "create",
    "insert",
    "update",
    "delete",
    "drop",
    "alter",
    "truncate",
    "grant",
    "revoke",
    "vacuum",
    "checkpoint",
    "call",
)


class SqlNotAllowed(Exception):
    """Raised when generated SQL fails validation. The message is user-safe."""


@dataclass
class ValidatedSql:
    """A statement that passed every check, with the text to execute."""

    sql: str
    relation: str


def _strip_literals_and_comments(sql: str) -> str:
    """Blank out string literals and comments before keyword scanning.

    Without this, a fee description containing the word "update" in a WHERE clause
    would be rejected, and a keyword hidden behind ``--`` would be missed.
    """
    out = re.sub(r"'(?:''|[^'])*'", "''", sql)
    out = re.sub(r'"(?:""|[^"])*"', '""', out)
    out = re.sub(r"--[^\n]*", " ", out)
    out = re.sub(r"/\*.*?\*/", " ", out, flags=re.DOTALL)
    return out


def _statement_types(sql: str) -> Optional[Sequence[str]]:
    """Classify statements with DuckDB's parser, or None if unavailable."""
    try:
        import duckdb

        con = duckdb.connect(":memory:")
        try:
            statements = con.extract_statements(sql)
        finally:
            con.close()
        return [str(getattr(s, "type", "")).rsplit(".", 1)[-1].upper() for s in statements]
    except Exception:
        # A parse failure is handled by the caller executing (and failing) safely;
        # the textual checks below still apply.
        return None


def validate_sql(
    sql: str,
    *,
    relation: str,
    allowed_relations: Optional[Iterable[str]] = None,
) -> ValidatedSql:
    """Check that ``sql`` is a single, read-only query over ``relation``.

    Args:
        sql: Candidate statement, as emitted by the model.
        relation: The one relation name the engine has registered.
        allowed_relations: Additional permitted names (e.g. a CTE alias). The
            registered relation is always allowed.

    Returns:
        The validated statement, stripped of a trailing semicolon.

    Raises:
        SqlNotAllowed: With a message safe to surface to the user.
    """
    if not sql or not sql.strip():
        raise SqlNotAllowed("No SQL was produced.")

    cleaned = sql.strip()
    # Models like to wrap output in markdown fences.
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```[a-zA-Z]*\s*", "", cleaned)
        cleaned = re.sub(r"```\s*$", "", cleaned).strip()

    scannable = _strip_literals_and_comments(cleaned)

    # One statement only. Reject a trailing semicolon plus anything after it,
    # which is the classic way to smuggle a second command past a naive check.
    body = scannable.rstrip().rstrip(";")
    if ";" in body:
        raise SqlNotAllowed("Only a single SQL statement is allowed.")

    types = _statement_types(cleaned)
    if types is not None:
        if len(types) != 1:
            raise SqlNotAllowed("Only a single SQL statement is allowed.")
        if types[0] not in _ALLOWED_STATEMENT_TYPES:
            raise SqlNotAllowed(
                f"Only SELECT statements are allowed, got {types[0]}."
            )
    else:
        # Parser unavailable: require the statement to begin as a read.
        if not re.match(r"^\s*(select|with)\b", scannable, re.IGNORECASE):
            raise SqlNotAllowed("Only SELECT statements are allowed.")

    lowered = scannable.lower()
    for keyword in _FORBIDDEN_KEYWORDS:
        if re.search(rf"\b{keyword}\b", lowered):
            raise SqlNotAllowed(f"The statement may not use `{keyword}`.")

    for function in _FORBIDDEN_FUNCTIONS:
        if re.search(rf"\b{re.escape(function)}\s*\(", lowered):
            raise SqlNotAllowed(
                f"The statement may not read external data via `{function}`."
            )

    permitted = {relation.lower()}
    if allowed_relations:
        permitted.update(r.lower() for r in allowed_relations)
    if not any(re.search(rf"\b{re.escape(name)}\b", lowered) for name in permitted):
        raise SqlNotAllowed(
            f"The statement must query `{relation}`."
        )

    return ValidatedSql(sql=cleaned.rstrip().rstrip(";"), relation=relation)
