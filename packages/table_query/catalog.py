"""Find the queryable tables behind a set of retrieved chunks.

One table is indexed three ways — the markdown grid, a description of its schema,
and one chunk per row — and a question about a table can surface any of them. The
grid is in fact the *likeliest* to be retrieved, because it holds the literal answer
text while the description is abstract.

Only the schema chunk was ever accepted here, and only it carries the artifact path,
so a reranked grid chunk resolved to nothing and the table went unqueried even when
retrieval had put it first. The path is not really missing though: it is determined
by ``document_id`` and ``table_id``, both of which every table chunk carries. This
module reconnects them, so any fragment of a table reaches the SQL engine.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

# Marks the chunk that describes a queryable table.
SCHEMA_CONTENT_TYPE = "table_schema"

# Every chunk kind that names a table. Ordered worst to best: when several chunks of
# one table are retrieved, the richest wins, because the schema chunk alone carries
# the sanitised column names, the legend, and text written for the SQL prompt.
CONTENT_TYPE_RANK: Dict[str, int] = {
    "table": 0,
    "table_row": 1,
    SCHEMA_CONTENT_TYPE: 2,
}

# How much of a non-schema chunk to use as prompt schema. A wide grid would
# otherwise swallow the SQL prompt; the authoritative column names and types come
# from ``profile_table`` at query time regardless.
_MAX_SYNTHESISED_SCHEMA_CHARS = 1200


@dataclass
class CatalogEntry:
    """A queryable table discovered among the retrieved chunks."""

    table_id: str
    document_id: str
    artifact_path: str
    schema_text: str
    caption: Optional[str] = None
    page: Optional[int] = None
    chunk_id: Optional[str] = None
    # Every column, including those the embedded description omits as identifiers or
    # timestamps. The prompt must render from this, not from `schema_text`, or the
    # model stops believing the pruned columns exist and cannot filter on them.
    columns: List[str] = field(default_factory=list)
    # Legend and footnote lines captured from below the table at ingest. Without
    # them a column of "C" and "M" is uninterpretable: the model can count the
    # values but cannot know that "C" is a chairperson.
    notes: List[str] = field(default_factory=list)

    def prompt_schema(self) -> str:
        """Schema for the SQL prompt: the embedded text plus any pruned columns."""
        listed = {
            line.strip().lstrip("- ").split(" (")[0]
            for line in self.schema_text.splitlines()
            if line.strip().startswith("-")
        }
        missing = [c for c in self.columns if c not in listed]

        schema = self.schema_text
        if missing:
            schema += "\nAlso queryable (identifier/timestamp columns): " + ", ".join(
                missing
            )
        # Appended even though `schema_text` usually already carries them: a chunk
        # written before notes existed has none, and repeating them costs a few
        # tokens against a query that would otherwise be unanswerable.
        if self.notes and "Notes from the surrounding text:" not in schema:
            schema += "\nNotes from the surrounding text:\n" + "\n".join(
                f"  {note}" for note in self.notes
            )
        return schema

    def exists(self) -> bool:
        return bool(self.artifact_path) and Path(self.artifact_path).is_file()


def _metadata(chunk: Any) -> dict:
    meta = getattr(chunk, "metadata", None)
    return dict(meta) if isinstance(meta, dict) else {}


def resolve_artifact_path(
    table_id: str,
    document_id: str,
    explicit: Optional[str] = None,
) -> str:
    """Locate a table's Parquet file.

    Schema and row chunks record the path; the markdown grid does not. It is
    reconstructible either way, because ingestion writes every artifact to
    ``artifact_dir()/<document_id>/<table_id>.parquet``. Callers still check
    :meth:`CatalogEntry.exists` — most small tables are indexed as markdown with no
    artifact at all, and a derived path for one of those simply will not resolve.
    """
    if explicit:
        return str(explicit)
    if not table_id or not document_id:
        return ""

    # Imported here: `artifacts` pulls in pandas, and this module is imported on
    # paths that only need to read chunk metadata.
    from packages.table_query.artifacts import artifact_dir

    try:
        return str(Path(artifact_dir()) / str(document_id) / f"{table_id}.parquet")
    except Exception:  # pragma: no cover - defensive, settings already guarded
        return ""


def _entry_from_chunk(chunk: Any, meta: Dict[str, Any]) -> Optional[CatalogEntry]:
    """Build a catalog entry from any chunk that names a table."""
    table_id = meta.get("table_id")
    if not table_id:
        return None

    document_id = str(meta.get("document_id") or getattr(chunk, "document_id", "") or "")
    path = resolve_artifact_path(
        str(table_id), document_id, meta.get("table_artifact_path")
    )
    if not path:
        return None

    is_schema = meta.get("content_type") == SCHEMA_CONTENT_TYPE
    content = getattr(chunk, "content", "") or ""

    return CatalogEntry(
        table_id=str(table_id),
        document_id=document_id,
        artifact_path=path,
        # A schema chunk *is* a description written for this prompt. Anything else
        # is raw table text, useful as a sample but truncated so it cannot crowd out
        # the rules that follow it.
        schema_text=content if is_schema else content[:_MAX_SYNTHESISED_SCHEMA_CHARS],
        caption=meta.get("table_caption"),
        page=meta.get("page_start"),
        chunk_id=getattr(chunk, "id", None),
        # Only the schema chunk's column list is the sanitised Parquet naming. A
        # grid chunk records display headers ("Board Governance, Remuneration &
        # Nomination"), which would be listed to the model as queryable columns that
        # do not exist. `profile_table` supplies the real names either way.
        columns=[str(c) for c in (meta.get("table_columns") or [])] if is_schema else [],
        notes=[str(n) for n in (meta.get("table_notes") or [])],
    )


def find_queryable_tables(chunks: Iterable[Any]) -> List[CatalogEntry]:
    """Return the queryable tables these chunks refer to, best first.

    Any chunk kind counts — grid, row or description — because a question about a
    table can retrieve any of them, and rejecting all but the description meant a
    table could rank first and still never be queried.

    One table yields one entry however many of its chunks were retrieved, and the
    entry is built from the richest chunk seen for it. Retrieval order is preserved
    by first appearance, so the table the question most likely concerns leads.
    """
    best: Dict[str, tuple[int, CatalogEntry]] = {}
    order: List[str] = []

    for chunk in chunks or []:
        meta = _metadata(chunk)
        rank = CONTENT_TYPE_RANK.get(str(meta.get("content_type") or ""))
        if rank is None:
            continue

        entry = _entry_from_chunk(chunk, meta)
        if entry is None:
            continue

        current = best.get(entry.table_id)
        if current is None:
            best[entry.table_id] = (rank, entry)
            order.append(entry.table_id)
        elif rank > current[0]:
            # A better-described chunk for a table already seen. Its rank position
            # is kept — the table was found where retrieval put it first.
            best[entry.table_id] = (rank, entry)

    return [best[table_id][1] for table_id in order if best[table_id][1].exists()]
