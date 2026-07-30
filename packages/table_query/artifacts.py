"""Write large tables to a queryable artifact, and describe them for retrieval.

A table too big to answer from context is stored as a small typed Parquet file. The
row data is deliberately *not* embedded — what gets embedded is a schema
description (caption, columns, dtypes, row count, a few sample rows), because a
grid of numbers has almost no lexical signal to match a natural-language question
against, while a description of what the table contains has plenty.

Type coercion is the risky part. Turning ``"3.75% per month"`` into ``3.75`` makes
the column arithmetic-capable but silently drops "per month", so every coerced
column keeps its original text in a ``<name>_raw`` companion. The SQL prompt is
told both exist, so a question about wording can still be answered exactly.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import structlog

logger = structlog.get_logger(__name__)

# Currency symbols and separators stripped when probing whether a column of text
# is really numeric. Deliberately conservative: a value must be *entirely*
# numeric once these are removed, so "Rs 2/1000" and "Rs.300 For Gramin - Rs.150"
# stay text rather than being silently reduced to one of their numbers.
_NUMERIC_STRIP = re.compile(r"[,\s₹$€£%]")
# Leading currency words, which this corpus uses far more than symbols
# ("Rs 250", "Rs.10,000", "INR 5000").
_CURRENCY_WORD = re.compile(r"^(?:rs\.?|inr|usd|eur|gbp|aed)\s*", re.IGNORECASE)
_NUMERIC_RE = re.compile(r"^[+-]?\d*\.?\d+$")


def _numeric_core(value: str) -> str:
    """Reduce a value to what should be left if it is purely a number."""
    text = (value or "").strip()
    text = _CURRENCY_WORD.sub("", text)
    return _NUMERIC_STRIP.sub("", text)


@dataclass
class TableArtifact:
    """A stored table plus everything needed to query and describe it."""

    table_id: str
    document_id: str
    path: str
    columns: List[str] = field(default_factory=list)
    dtypes: Dict[str, str] = field(default_factory=dict)
    row_count: int = 0
    caption: Optional[str] = None
    page: Optional[int] = None
    sample_rows: List[List[str]] = field(default_factory=list)


def parse_markdown_grid(text: str) -> Tuple[Optional[str], List[str], List[List[str]]]:
    """Pull ``(caption, header, rows)`` out of a rendered markdown table."""
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    caption: Optional[str] = None
    if lines and not lines[0].startswith("|"):
        caption = lines.pop(0)

    def cells(line: str) -> List[str]:
        return [c.strip().replace("\\|", "|") for c in line.strip().strip("|").split("|")]

    grid = [cells(ln) for ln in lines if ln.startswith("|")]
    # Drop the header separator row.
    grid = [
        row
        for row in grid
        if not all(set(c) <= {"-", ":"} and c for c in row if c != "")
        or not row
    ]
    grid = [row for row in grid if any(c for c in row)]
    if not grid:
        return caption, [], []
    return caption, grid[0], grid[1:]


def _looks_numeric(values: Sequence[str]) -> bool:
    """Whether every non-empty value is a number once symbols are stripped."""
    seen = 0
    for value in values:
        text = (value or "").strip()
        if not text:
            continue
        if not _NUMERIC_RE.match(_numeric_core(text)):
            return False
        seen += 1
    return seen > 0


def _coercion_loses_information(values: Sequence[str]) -> bool:
    """Whether coercing these values would discard anything.

    A clean integer column needs no ``_raw`` companion; one holding "Rs 250" or
    "3.75% per month" does, because the units are the part a user may ask about.
    """
    for value in values:
        text = (value or "").strip()
        if not text:
            continue
        if _numeric_core(text) != text:
            return True
    return False


def _to_number(value: str) -> Optional[float]:
    text = _numeric_core(value)
    if not _NUMERIC_RE.match(text):
        return None
    try:
        return float(text)
    except ValueError:
        return None


def _safe_column_name(name: str, used: set[str], index: int) -> str:
    """Make a header safe to reference from SQL without quoting."""
    cleaned = re.sub(r"[^0-9a-zA-Z_]+", "_", (name or "").strip().lower()).strip("_")
    if not cleaned or cleaned[0].isdigit():
        cleaned = f"col_{index}" if not cleaned else f"c_{cleaned}"
    candidate = cleaned
    suffix = 2
    while candidate in used:
        candidate = f"{cleaned}_{suffix}"
        suffix += 1
    used.add(candidate)
    return candidate


def build_frame(header: Sequence[str], rows: Sequence[Sequence[str]]) -> Any:
    """Build a typed DataFrame, keeping the original text of coerced columns.

    A column whose values are all numeric once currency symbols and separators are
    removed becomes a float column, so SQL can average and sort it. Because that
    discards units ("per month", "%"), the original strings are preserved in a
    ``<name>_raw`` column rather than thrown away.
    """
    import pandas as pd

    used: set[str] = set()
    names = [_safe_column_name(h, used, i) for i, h in enumerate(header)]
    width = len(names)

    columns: Dict[str, List[Any]] = {}
    for index, name in enumerate(names):
        raw = [
            (row[index] if index < len(row) else "") or ""
            for row in rows
        ]
        if _looks_numeric(raw):
            columns[name] = [_to_number(v) for v in raw]
            # Only keep the original text when coercion actually dropped
            # something; a clean integer column would just be schema noise.
            if _coercion_loses_information(raw):
                columns[f"{name}_raw"] = raw
        else:
            columns[name] = raw

    _ = width
    return pd.DataFrame(columns)


def artifact_dir() -> Path:
    """Root directory for table artifacts, from settings."""
    try:
        from packages.shared.config import get_settings

        return Path(get_settings().table.artifact_dir)
    except Exception:
        return Path("./data/tables")


def write_artifact(
    *,
    document_id: str,
    table_id: str,
    header: Sequence[str],
    rows: Sequence[Sequence[str]],
    caption: Optional[str] = None,
    page: Optional[int] = None,
    root: Optional[Path] = None,
) -> Optional[TableArtifact]:
    """Persist a table as Parquet and return its descriptor.

    Returns ``None`` when the table cannot be written, so ingestion continues with
    the markdown chunk alone rather than failing.
    """
    if not header or not rows:
        return None

    base = Path(root) if root is not None else artifact_dir()
    target_dir = base / str(document_id)
    try:
        target_dir.mkdir(parents=True, exist_ok=True)
        frame = build_frame(header, rows)
        path = target_dir / f"{table_id}.parquet"
        frame.to_parquet(path, index=False)
    except Exception as exc:
        logger.warning(
            "table_artifact_write_failed",
            document_id=document_id,
            table_id=table_id,
            error=str(exc),
        )
        return None

    dtypes = {str(c): str(frame[c].dtype) for c in frame.columns}
    sample = [
        [("" if v is None else str(v)) for v in row]
        for row in frame.head(3).itertuples(index=False)
    ]
    return TableArtifact(
        table_id=table_id,
        document_id=str(document_id),
        path=str(path),
        columns=[str(c) for c in frame.columns],
        dtypes=dtypes,
        row_count=int(frame.shape[0]),
        caption=caption,
        page=page,
        sample_rows=sample,
    )


def schema_description(artifact: TableArtifact) -> str:
    """Human-readable description of a table, for embedding and for the prompt.

    This is what retrieval matches on. It names the table, its columns and their
    types, and shows a few rows, so a question like "what is the rate for 1 year"
    can find the table without any row ever having been embedded.
    """
    lines: List[str] = []
    title = artifact.caption or "Table"
    lines.append(f"Queryable table: {title}")
    if artifact.page:
        lines.append(f"Source page: {artifact.page}")
    lines.append(f"Rows: {artifact.row_count}")
    lines.append("Columns:")
    for column in artifact.columns:
        dtype = artifact.dtypes.get(column, "text")
        note = ""
        if column.endswith("_raw"):
            note = "  (original text of the numeric column above)"
        lines.append(f"  - {column} ({dtype}){note}")
    if artifact.sample_rows:
        lines.append("Sample rows:")
        for row in artifact.sample_rows:
            lines.append("  " + " | ".join(row))
    return "\n".join(lines)
