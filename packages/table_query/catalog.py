"""Find the queryable table behind a set of retrieved chunks.

Retrieval surfaces a table by matching its *schema description* chunk, which
carries the artifact path in its metadata. This module reads that back out, so the
agent never has to guess a path or scan a directory.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, List, Optional

# Marks the chunk that describes a queryable table.
SCHEMA_CONTENT_TYPE = "table_schema"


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

    def exists(self) -> bool:
        return bool(self.artifact_path) and Path(self.artifact_path).is_file()


def _metadata(chunk: Any) -> dict:
    meta = getattr(chunk, "metadata", None)
    return dict(meta) if isinstance(meta, dict) else {}


def find_queryable_tables(chunks: Iterable[Any]) -> List[CatalogEntry]:
    """Return the queryable tables referenced by these chunks, best first.

    Retrieval order is preserved, so the highest-ranked schema chunk comes first —
    that is the table the question most likely concerns.
    """
    entries: List[CatalogEntry] = []
    seen: set[str] = set()

    for chunk in chunks or []:
        meta = _metadata(chunk)
        if meta.get("content_type") != SCHEMA_CONTENT_TYPE:
            continue
        path = meta.get("table_artifact_path")
        table_id = meta.get("table_id")
        if not path or not table_id or table_id in seen:
            continue
        seen.add(str(table_id))
        entries.append(
            CatalogEntry(
                table_id=str(table_id),
                document_id=str(meta.get("document_id") or ""),
                artifact_path=str(path),
                schema_text=getattr(chunk, "content", "") or "",
                caption=meta.get("table_caption"),
                page=meta.get("page_start"),
                chunk_id=getattr(chunk, "id", None),
            )
        )

    return [e for e in entries if e.exists()]
