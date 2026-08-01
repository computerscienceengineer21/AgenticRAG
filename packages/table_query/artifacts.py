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
from decimal import Decimal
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
    # Source-header names judged worth embedding, and those judged identifiers or
    # bookkeeping. Both remain queryable; only the embedded text differs.
    informative_columns: List[str] = field(default_factory=list)
    noise_columns: List[str] = field(default_factory=list)
    primary_key_column: Optional[str] = None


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
    """Whether every non-empty value is a single parseable quantity."""
    from packages.numeric.quantity import parse_quantity

    seen = 0
    for value in values:
        text = (value or "").strip()
        if not text:
            continue
        if parse_quantity(text) is None:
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


def _to_number(value: str, *, unit: str = "") -> Optional[Decimal]:
    """Coerce a written amount to an exact number.

    Delegates to ``packages.numeric`` so the table path and the derivation path agree
    about what "₹2.5 lakh" or "(1,234)" means, and returns :class:`~decimal.Decimal`
    rather than float — money summed in binary floating point is wrong in the last
    place, which breaks any comparison against a stated total.
    """
    from packages.numeric.quantity import parse_quantity

    quantity = parse_quantity(value, default_unit=unit)
    if quantity is None:
        return None
    # Percentages are not money and must not be scaled or summed as such, but they
    # are still legitimately numeric for sorting and comparison.
    return quantity.base_value()


# Columns that carry no meaning a person would search for. They stay in the Parquet
# and in the SQL prompt — only the embedded description omits them, because on a wide
# table they crowd out the words that decide whether the table is retrieved at all.
_NOISE_NAME_RE = re.compile(
    r"(^|_)(id|uuid|guid|hash|checksum|version|rev|etag|token|seq|sequence)$"
    r"|^(id|uuid|guid|hash|checksum)(_|$)"
    r"|(created|updated|modified|inserted|deleted)_?(at|on|time|ts)$"
    r"|_?timestamp$",
    re.IGNORECASE,
)


def is_noise_column(name: str, values: Sequence[str]) -> bool:
    """Whether a column is an identifier or bookkeeping field rather than content.

    Judged conservatively: dropping a column a user might ask about is worse than
    keeping a noisy one, so shape-based detection requires values to be *both*
    near-unique and opaque (no spaces, not short codes people quote).
    """
    if _NOISE_NAME_RE.search(name or ""):
        return True

    present = [v for v in values if (v or "").strip()]
    if len(present) < 8:
        return False
    unique_ratio = len(set(present)) / len(present)
    if unique_ratio < 0.98:
        return False
    # Opaque means long, spaceless and mostly hex/alphanumeric — a UUID or digest,
    # not "BR0042", which a user would plausibly quote.
    opaque = sum(1 for v in present if len(v) >= 16 and " " not in v)
    return opaque / len(present) > 0.9


def classify_columns(
    header: Sequence[str], rows: Sequence[Sequence[str]]
) -> Tuple[List[str], List[str]]:
    """Split source columns into ``(informative, noise)``, preserving order."""
    informative: List[str] = []
    noise: List[str] = []
    for index, name in enumerate(header):
        values = [
            (row[index] if index < len(row) else "") or "" for row in rows
        ]
        (noise if is_noise_column(name, values) else informative).append(name)
    return informative, noise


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


def column_units(
    header: Sequence[str], caption: Optional[str] = None
) -> Dict[str, str]:
    """Scale implied by each column's header, falling back to the table caption.

    A bank report writes the scale once — "₹ in billion" in a header or caption — and
    every cell beneath it is implicitly at that scale. Without this the cell 972.55 is
    read as 972.55, and adding it to a figure from a table in crore is wrong by orders
    of magnitude while looking entirely reasonable.
    """
    from packages.numeric.quantity import detect_header_unit

    per_column = {name: detect_header_unit(name or "") or "" for name in header}

    # The scale is usually declared once in the stub header — the top-left cell that
    # labels the rows, as in "₹ in billion, except percentages" — or in the caption.
    # It describes the whole table, so it applies to the numeric columns rather than
    # to the column it happens to be written in.
    table_unit = detect_header_unit(caption or "") or ""
    if not table_unit:
        declared = [u for u in per_column.values() if u]
        if len(set(declared)) == 1:
            table_unit = declared[0]

    return {name: (unit or table_unit) for name, unit in per_column.items()}


def build_frame(
    header: Sequence[str],
    rows: Sequence[Sequence[str]],
    *,
    caption: Optional[str] = None,
) -> Any:
    """Build a typed DataFrame, keeping the original text of coerced columns.

    A column whose values are all numeric once currency symbols and separators are
    removed becomes a float column, so SQL can average and sort it. Because that
    discards units ("per month", "%"), the original strings are preserved in a
    ``<name>_raw`` column rather than thrown away.
    """
    import pandas as pd

    used: set[str] = set()
    names = [_safe_column_name(h, used, i) for i, h in enumerate(header)]
    units = column_units(header, caption)
    width = len(names)

    columns: Dict[str, List[Any]] = {}
    for index, name in enumerate(names):
        raw = [
            (row[index] if index < len(row) else "") or ""
            for row in rows
        ]
        if _looks_numeric(raw):
            unit = units.get(header[index], "")
            columns[name] = [_to_number(v, unit=unit) for v in raw]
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
        frame = build_frame(header, rows, caption=caption)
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

    # pandas reports a Decimal column as "object", which tells the SQL prompt nothing
    # about whether it can be summed. Report the useful type instead.
    def _describe_dtype(column: Any) -> str:
        series = frame[column]
        if str(series.dtype) == "object":
            first = next((v for v in series if v is not None), None)
            if isinstance(first, Decimal):
                return "decimal"
        return str(series.dtype)

    dtypes = {str(c): _describe_dtype(c) for c in frame.columns}
    informative, noise = classify_columns(header, rows)

    # Sample rows are part of the embedded text, so they are pruned to the same
    # columns as the description. Showing full rows would put the UUIDs straight
    # back into the embedding that pruning exists to clean up.
    noise_slugs = {_slug(c) for c in noise}
    sample_columns = [
        c
        for c in frame.columns
        if _slug(str(c)[: -len("_raw")] if str(c).endswith("_raw") else str(c))
        not in noise_slugs
    ] or list(frame.columns)
    sample = [
        [("" if v is None else str(v)) for v in row]
        for row in frame.head(3)[sample_columns].itertuples(index=False)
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
        informative_columns=informative,
        noise_columns=noise,
        primary_key_column=infer_primary_key(header, rows),
    )


def infer_primary_key(
    header: Sequence[str], rows: Sequence[Sequence[str]]
) -> Optional[str]:
    """Name the column that identifies a row, when one is obvious.

    The leftmost column whose values are unique, present and not purely numeric —
    ``branch_code`` rather than a running count. Returns None when no column
    qualifies, in which case callers fall back to the row index.
    """
    for index, name in enumerate(header):
        values = [
            ((row[index] if index < len(row) else "") or "").strip() for row in rows
        ]
        present = [v for v in values if v]
        if len(present) != len(values) or len(present) < 2:
            continue
        if len(set(present)) != len(present):
            continue
        if all(_to_number(v) is not None for v in present):
            continue
        return name
    return None


def schema_description(artifact: TableArtifact) -> str:
    """Human-readable description of a table, for embedding.

    This is what retrieval matches on, so identifier and bookkeeping columns are
    summarised rather than listed: on a wide table, a wall of UUIDs and timestamps
    dilutes the words that decide whether this table is the right one. Those columns
    stay in the Parquet and are still named in the SQL prompt, which renders from the
    full column list rather than from this text.
    """
    noise = {_slug(c) for c in artifact.noise_columns}
    lines: List[str] = []
    title = artifact.caption or "Table"
    lines.append(f"Queryable table: {title}")
    if artifact.page:
        lines.append(f"Source page: {artifact.page}")
    lines.append(f"Rows: {artifact.row_count}")
    lines.append("Columns:")

    hidden = 0
    for column in artifact.columns:
        base = column[: -len("_raw")] if column.endswith("_raw") else column
        if _slug(base) in noise:
            hidden += 1
            continue
        dtype = artifact.dtypes.get(column, "text")
        note = "  (original text of the numeric column above)" if column.endswith("_raw") else ""
        lines.append(f"  - {column} ({dtype}){note}")

    if hidden:
        lines.append(
            f"  (plus {hidden} identifier/timestamp column(s), queryable but not listed)"
        )
    if artifact.sample_rows:
        lines.append("Sample rows:")
        for row in artifact.sample_rows:
            lines.append("  " + " | ".join(row))
    return "\n".join(lines)


def _slug(name: str) -> str:
    """Normalise a source header the way `_safe_column_name` does, for comparison."""
    return re.sub(r"[^0-9a-zA-Z_]+", "_", (name or "").strip().lower()).strip("_")


def render_rows(
    artifact: TableArtifact,
    header: Sequence[str],
    rows: Sequence[Sequence[str]],
    *,
    max_rows: int,
) -> List[Dict[str, Any]]:
    """Render each row as a retrievable text chunk plus its identity.

    Templated rather than model-written: a sentence per row from an LLM would mean
    thousands of calls to ingest one spreadsheet. Values come from the *source* text,
    so a coerced column reads ``Rs 250`` rather than ``250.0``.

    Returns a list of ``{"content", "row_id", "primary_key", "row_index"}``, capped at
    ``max_rows`` — one vector per row does not scale to a 50,000-row sheet.
    """
    noise = {_slug(c) for c in artifact.noise_columns}
    keep = [(i, name) for i, name in enumerate(header) if _slug(name) not in noise]
    if not keep:
        keep = list(enumerate(header))

    key_index: Optional[int] = None
    if artifact.primary_key_column:
        for i, name in enumerate(header):
            if name == artifact.primary_key_column:
                key_index = i
                break

    title = artifact.caption or "Table"
    out: List[Dict[str, Any]] = []
    for row_index, row in enumerate(rows[:max_rows]):
        def cell(i: int) -> str:
            return ((row[i] if i < len(row) else "") or "").strip()

        pairs = [f"{name}: {cell(i)}" for i, name in keep if cell(i)]
        if not pairs:
            continue
        primary_key = cell(key_index) if key_index is not None else ""
        label = primary_key or f"row {row_index + 1}"
        out.append(
            {
                "content": f"{title} — {label}\n" + "; ".join(pairs),
                "row_id": f"{artifact.table_id}-r{row_index}",
                "primary_key": primary_key or None,
                "row_index": row_index,
            }
        )
    return out
