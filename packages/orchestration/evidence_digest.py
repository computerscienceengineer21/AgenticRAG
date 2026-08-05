"""Describe what the corpus actually holds for a query, before anything is planned.

The query transform stage has always rewritten the *wording* of a question. It could
not do more than that, because it never saw a single chunk: its ``retrieval_context``
field existed but was populated nowhere outside tests. So it could not know whether
the corpus holds a table, whether that table bears on the question, or whether the
answer needs two lookups rather than one.

This module closes that gap. A cheap wide retrieval pass is summarised into a digest
small enough to sit in a prompt — what documents came back, what they are about, and
crucially which of them describe a *queryable* table with its real column types. A
planner reading this can decide "retrieve twice then run SQL over table T" instead of
guessing.

The digest is deliberately lossy. It is a hint for planning, not evidence for
answering: every figure the answer eventually cites is read from the chunks
themselves, further down the pipeline.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Optional

import structlog

from packages.table_query.catalog import CatalogEntry, find_queryable_tables

logger = structlog.get_logger(__name__)

# How much of a chunk survives into the digest. Enough to tell a planner what the
# passage is about, far too little to answer from — which is the point.
PREVIEW_CHARS = 220

# Metadata keys worth showing a planner as filterable dimensions. Anything else on a
# chunk is either an identifier (no filter value), an internal score, or free text.
FACET_KEYS = ("document_type", "content_type", "section", "source", "category", "year")

# Values per facet. A facet with more distinct values than this is high-cardinality —
# listing it in full would crowd out the chunk previews without helping.
MAX_FACET_VALUES = 8

# Tables profiled against DuckDB for their real column types. Every table the planner
# may choose needs real types, not just the top-ranked couple — picking a table and
# then writing a comparison against a guessed type is a binder error, not an answer.
# Bounded by the same limit as the digest itself, since each profile opens a
# connection and reads the artifact.
MAX_PROFILED_TABLES = 4


@dataclass
class ChunkPreview:
    """One retrieved passage, reduced to what a planner needs to recognise it."""

    chunk_id: str
    filename: str = ""
    page: Optional[int] = None
    content_type: str = ""
    preview: str = ""


@dataclass
class TableFacet:
    """A queryable table found among the probe results.

    ``schema`` is what the SQL prompt would be given for this table, so a planner
    choosing a table sees exactly the columns the eventual query can use.
    """

    table_id: str
    caption: Optional[str] = None
    schema: str = ""
    row_count: int = 0
    page: Optional[int] = None
    column_types: List[tuple[str, str]] = field(default_factory=list)
    columns: List[str] = field(default_factory=list)
    notes: List[str] = field(default_factory=list)
    # False when the table came from the catalog rather than from retrieval — it is
    # offered to the planner on the strength of existing, not of ranking.
    retrieved: bool = True


@dataclass
class EvidenceDigest:
    """A prompt-sized description of what a probe retrieval surfaced."""

    chunk_previews: List[ChunkPreview] = field(default_factory=list)
    tables: List[TableFacet] = field(default_factory=list)
    document_types: List[str] = field(default_factory=list)
    metadata_facets: Dict[str, List[str]] = field(default_factory=dict)
    probe_chunk_count: int = 0

    @property
    def is_empty(self) -> bool:
        """True when the probe found nothing worth planning against."""
        return not self.chunk_previews and not self.tables

    def table_ids(self) -> List[str]:
        """Ids a plan is allowed to name. Anything else the planner invented."""
        return [table.table_id for table in self.tables]

    def to_prompt_block(self, max_chars: int = 4000) -> str:
        """Render the digest for an LLM prompt, truncated to a character budget.

        Tables are rendered first and are never dropped by truncation: a planner that
        loses a passage preview merely plans with less colour, but one that loses a
        table stops believing the table exists and cannot plan SQL at all.
        """
        parts: List[str] = []

        if self.tables:
            parts.append("QUERYABLE TABLES (use these exact table_id values):")
            for table in self.tables:
                header = f'- table_id: {table.table_id}'
                if table.caption:
                    header += f' — "{table.caption}"'
                if table.row_count:
                    header += f" ({table.row_count} rows)"
                parts.append(header)
                # Column names only, not the whole ingest description. A document
                # can hold twenty tables, and twenty schema blobs with their sample
                # rows would crowd out everything else in the prompt.
                if table.column_types:
                    rendered = ", ".join(f"{name} {dtype}" for name, dtype in table.column_types)
                elif table.columns:
                    rendered = ", ".join(table.columns)
                else:
                    rendered = ""
                if rendered:
                    parts.append(f"  columns: {rendered}")
                # The legend decoding the cells. On a table of bare codes this is
                # what tells the planner the question is answerable at all.
                for note in table.notes[:4]:
                    parts.append(f"  note: {note}")
            parts.append("")

        if self.document_types:
            parts.append(f"DOCUMENT TYPES PRESENT: {', '.join(self.document_types)}")

        if self.metadata_facets:
            parts.append("FILTERABLE METADATA:")
            for key, values in self.metadata_facets.items():
                parts.append(f"- {key}: {', '.join(values)}")

        table_block = "\n".join(parts)
        remaining = max_chars - len(table_block)

        preview_parts: List[str] = []
        if self.chunk_previews and remaining > 0:
            preview_parts.append("")
            preview_parts.append(
                f"RETRIEVED PASSAGES ({self.probe_chunk_count} found, previews only):"
            )
            for preview in self.chunk_previews:
                locator = preview.filename or preview.chunk_id
                if preview.page is not None:
                    locator += f" p.{preview.page}"
                line = f"- [{locator}] {preview.preview}"
                if len("\n".join(preview_parts)) + len(line) > remaining:
                    preview_parts.append("- … further passages omitted")
                    break
                preview_parts.append(line)

        return "\n".join(parts + preview_parts).strip()

    def to_dict(self) -> Dict[str, Any]:
        """Serialisable form, for ``Query.metadata`` and the Execution Inspector."""
        return {
            "chunk_previews": [
                {
                    "chunk_id": preview.chunk_id,
                    "filename": preview.filename,
                    "page": preview.page,
                    "content_type": preview.content_type,
                    "preview": preview.preview,
                }
                for preview in self.chunk_previews
            ],
            "tables": [
                {
                    "table_id": table.table_id,
                    "caption": table.caption,
                    "schema": table.schema,
                    "row_count": table.row_count,
                    "page": table.page,
                    "column_types": [list(pair) for pair in table.column_types],
                    "columns": list(table.columns),
                    "notes": list(table.notes),
                    "retrieved": table.retrieved,
                }
                for table in self.tables
            ],
            "document_types": list(self.document_types),
            "metadata_facets": {k: list(v) for k, v in self.metadata_facets.items()},
            "probe_chunk_count": self.probe_chunk_count,
        }


def _metadata(chunk: Any) -> Dict[str, Any]:
    meta = getattr(chunk, "metadata", None)
    return dict(meta) if isinstance(meta, dict) else {}


def _preview_text(chunk: Any) -> str:
    """Collapse a chunk to a single-line preview."""
    content = getattr(chunk, "content", "") or ""
    collapsed = " ".join(str(content).split())
    if len(collapsed) <= PREVIEW_CHARS:
        return collapsed
    return collapsed[:PREVIEW_CHARS].rstrip() + "…"


def _profile_table(entry: CatalogEntry) -> tuple[List[tuple[str, str]], int]:
    """Read a table's real DuckDB column types and row count.

    Failures degrade to the ingest-time schema text rather than propagating: an
    unreadable artifact should cost the planner some precision, not the whole query.

    Returns:
        ``(column_types, row_count)``; ``([], 0)`` when the artifact cannot be read.
    """
    try:
        from packages.table_query.engine import profile_table

        profile = profile_table(entry.artifact_path, limit=0)
    except Exception as exc:  # pragma: no cover - defensive, engine already guards
        logger.warning("digest_profile_failed", table_id=entry.table_id, error=str(exc)[:200])
        return [], 0

    if not profile.ok:
        return [], 0
    return list(profile.columns), profile.row_count


def build_evidence_digest(
    chunks: Iterable[Any],
    *,
    catalog_chunks: Iterable[Any] = (),
    max_previews: int = 15,
    max_tables: int = 12,
) -> EvidenceDigest:
    """Summarise what the corpus holds for a query, for the planner to read.

    Args:
        chunks: Chunks from the probe pass, best first — retrieval order is kept,
            so the previews a truncated digest keeps are the highest-ranked ones.
        catalog_chunks: Table schema chunks fetched by lookup rather than by
            ranking. A schema description is short and loses BM25 to the prose
            discussing the same subject, so a table the question is *about* can sit
            far outside any sensible ``top_k``; enumerating the tables removes that
            failure entirely. Retrieved tables still come first, because ranking is
            weak evidence but it is not no evidence.
        max_previews: How many passage previews to include.
        max_tables: How many queryable tables to describe.

    Returns:
        An :class:`EvidenceDigest`. Never raises: a digest that cannot be built comes
        back empty, and an empty digest simply means the planner works as it does
        today, from the query text alone.
    """
    chunk_list = list(chunks or [])

    previews: List[ChunkPreview] = []
    document_types: List[str] = []
    facets: Dict[str, List[str]] = {}

    for chunk in chunk_list:
        meta = _metadata(chunk)
        content_type = str(meta.get("content_type") or "")

        # The schema chunk is machine-generated boilerplate; it is reported far more
        # usefully under TABLES, and as a preview it would crowd out real prose.
        if content_type != "table_schema" and len(previews) < max_previews:
            previews.append(
                ChunkPreview(
                    chunk_id=str(getattr(chunk, "id", "") or ""),
                    filename=str(meta.get("filename") or meta.get("source") or ""),
                    page=meta.get("page_start"),
                    content_type=content_type,
                    preview=_preview_text(chunk),
                )
            )

        doc_type = meta.get("document_type")
        if doc_type and str(doc_type) not in document_types:
            document_types.append(str(doc_type))

        for key in FACET_KEYS:
            value = meta.get(key)
            if value is None or value == "":
                continue
            values = facets.setdefault(key, [])
            text = str(value)
            if text not in values and len(values) < MAX_FACET_VALUES:
                values.append(text)

    # Retrieved tables lead; catalogued ones fill in behind, deduplicated by id.
    retrieved_entries = find_queryable_tables(chunk_list)
    seen_ids = {entry.table_id for entry in retrieved_entries}
    catalog_entries = [
        entry
        for entry in find_queryable_tables(list(catalog_chunks or []))
        if entry.table_id not in seen_ids
    ]

    tables: List[TableFacet] = []
    for index, entry in enumerate((retrieved_entries + catalog_entries)[:max_tables]):
        # Only the leading few are profiled: each opens a DuckDB connection and
        # reads the artifact, and a twenty-table catalog cannot pay that per table.
        column_types, row_count = (
            _profile_table(entry) if index < MAX_PROFILED_TABLES else ([], 0)
        )
        tables.append(
            TableFacet(
                table_id=entry.table_id,
                caption=entry.caption,
                schema=entry.prompt_schema(),
                row_count=row_count,
                page=entry.page,
                column_types=column_types,
                columns=list(entry.columns),
                notes=list(entry.notes),
                retrieved=index < len(retrieved_entries),
            )
        )

    digest = EvidenceDigest(
        chunk_previews=previews,
        tables=tables,
        document_types=document_types,
        metadata_facets=facets,
        probe_chunk_count=len(chunk_list),
    )

    logger.info(
        "evidence_digest_built",
        chunks=len(chunk_list),
        previews=len(previews),
        tables=len(tables),
        document_types=len(document_types),
    )
    return digest
