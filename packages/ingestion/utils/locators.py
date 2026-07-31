"""Document locator utilities for page, line, and character provenance."""

from __future__ import annotations

import os
from typing import Any, Dict, List, Optional, Tuple

from packages.shared.types import Document

# Document-level fields kept on Document.metadata for locator math only;
# must not be copied onto chunks or passed into LlamaIndex node metadata.
DOCUMENT_LEVEL_METADATA_KEYS = frozenset({"page_boundaries"})

# Minimal keys safe to attach to LlamaIndex nodes (must stay small vs chunk_size).
LLAMA_NODE_METADATA_KEYS = frozenset(
    {"filename", "corpus_id", "document_id", "content_type"}
)

# Fields persisted on chunks in Elasticsearch / Qdrant payloads.
INDEX_STORAGE_METADATA_KEYS = frozenset(
    {
        "corpus_id",
        "document_id",
        "filename",
        "source",
        "page_start",
        "page_end",
        "line_start",
        "line_end",
        "char_start",
        "char_end",
        "chunk_strategy",
        "chunk_type",
        "should_index",
        "chunker_executor",
        "resolved_chunker_registry_key",
        "heading_path",
        "page_title",
        "page_url",
        "canonical_url",
        "source_url",
        "links",
        # Table identity. This whitelist is the effective storage schema, so a
        # field absent here is dropped before indexing however carefully it was
        # attached upstream — which is what silently swallowed the pre-existing
        # `likely_table` flag.
        "content_type",
        "table_id",
        "table_caption",
        "table_columns",
        "table_part",
        "table_artifact_path",
        "table_sql",
        # Row identity, so a retrieved row can be cited and the full record
        # reconstructed from the artifact.
        "row_id",
        "primary_key",
        "table_row_index",
        # Which kind of region a chunk came from, so a retrieved chunk can be traced
        # back to the handler that produced it.
        "segment_kind",
        "segment_part",
    }
)


def slim_metadata_for_nodes(metadata: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    """Drop document-level metadata that LlamaIndex cannot attach to small chunks."""
    if not metadata:
        return {}
    return {key: value for key, value in metadata.items() if key not in DOCUMENT_LEVEL_METADATA_KEYS}


def slim_metadata_for_llama(metadata: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    """Keep only tiny metadata keys for LlamaIndex node parsers."""
    slim = slim_metadata_for_nodes(metadata)
    return {key: value for key, value in slim.items() if key in LLAMA_NODE_METADATA_KEYS}


def slim_metadata_for_storage(metadata: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    """Keep citation and identity fields on indexed chunk metadata."""
    if not metadata:
        return {}
    return {key: value for key, value in metadata.items() if key in INDEX_STORAGE_METADATA_KEYS}


_WORD_EXTENSIONS = frozenset({".doc", ".docx"})


def is_word_document(filename: Optional[str] = None, source: Optional[str] = None) -> bool:
    """Return True when the document path ends with .doc or .docx."""
    for value in (filename, source):
        if not value:
            continue
        ext = os.path.splitext(str(value))[1].lower()
        if ext in _WORD_EXTENSIONS:
            return True
    return False


def build_page_boundaries(pages_text: List[str]) -> Tuple[str, List[Dict[str, int]]]:
    """
    Join page texts with newlines and record char offsets per page.

    Returns:
        (full_text, page_boundaries) where each boundary is
        {page, char_start, char_end} with 1-based page numbers.
    """
    if not pages_text:
        return "", []

    parts: List[str] = []
    boundaries: List[Dict[str, int]] = []
    offset = 0

    for page_num, text in enumerate(pages_text, start=1):
        char_start = offset
        char_end = offset + len(text)
        boundaries.append({"page": page_num, "char_start": char_start, "char_end": char_end})
        parts.append(text)
        offset = char_end + 1  # account for joining newline

    full_text = "\n".join(parts)
    return full_text, boundaries


def char_to_page(char_pos: int, page_boundaries: List[Dict[str, int]]) -> Optional[int]:
    """Map a character offset to a 1-based page number."""
    if not page_boundaries:
        return None

    for boundary in page_boundaries:
        start = int(boundary["char_start"])
        end = int(boundary["char_end"])
        if start <= char_pos < end:
            return int(boundary["page"])

    last = page_boundaries[-1]
    if char_pos >= int(last["char_end"]):
        return int(last["page"])
    return int(page_boundaries[0]["page"])


def char_to_line(doc_content: str, char_pos: int) -> int:
    """Return 1-based line number for a character offset in document content."""
    if char_pos <= 0:
        return 1
    clamped = min(char_pos, len(doc_content))
    return doc_content[:clamped].count("\n") + 1


def char_to_page_line(
    doc_content: str,
    char_pos: int,
    page_boundaries: List[Dict[str, int]],
    page_num: Optional[int],
) -> int:
    """Return 1-based line number within a page, or document-global if no page context."""
    if page_num is None or not page_boundaries:
        return char_to_line(doc_content, char_pos)

    boundary = next((b for b in page_boundaries if int(b["page"]) == page_num), None)
    if boundary is None:
        return char_to_line(doc_content, char_pos)

    page_char_start = int(boundary["char_start"])
    page_char_end = int(boundary["char_end"])
    page_text = doc_content[page_char_start:page_char_end]
    page_char_pos = char_pos - page_char_start
    return char_to_line(page_text, page_char_pos)


def resolve_char_offsets(
    doc: Document,
    char_start: Optional[int],
    char_end: Optional[int],
    chunk_text: str,
) -> Tuple[Optional[int], Optional[int]]:
    """Resolve char offsets from LlamaIndex indices or by searching chunk text."""
    content = doc.content or ""
    if char_start is not None and char_end is not None:
        return int(char_start), int(char_end)

    if not chunk_text.strip() or not content:
        return None, None

    needle = chunk_text.strip()
    idx = content.find(needle)
    if idx == -1:
        idx = content.find(needle[: min(len(needle), 80)])
    if idx == -1:
        return None, None
    return idx, idx + len(needle)


def enrich_chunk_locators(
    doc: Document,
    char_start: Optional[int],
    char_end: Optional[int],
    base_metadata: Dict[str, Any],
    *,
    chunk_text: str = "",
) -> Dict[str, Any]:
    """
    Merge base metadata with source/filename and computed page/line locators.
    """
    metadata = dict(base_metadata)
    resolved_start, resolved_end = resolve_char_offsets(doc, char_start, char_end, chunk_text)

    if doc.source:
        metadata.setdefault("source", doc.source)
    filename = metadata.get("filename")
    if not filename and doc.source:
        metadata.setdefault("filename", os.path.basename(str(doc.source)))

    content = doc.content or ""
    page_boundaries = metadata.get("page_boundaries") or doc.metadata.get("page_boundaries") or []
    word_document = is_word_document(
        str(filename) if filename else None,
        str(doc.source) if doc.source else None,
    )

    if word_document:
        if resolved_start is not None:
            metadata["char_start"] = resolved_start
            metadata["line_start"] = char_to_line(content, resolved_start)
        if resolved_end is not None:
            metadata["char_end"] = resolved_end
            metadata["line_end"] = char_to_line(content, max(resolved_end - 1, 0))
    else:
        if resolved_start is not None:
            page_start = char_to_page(resolved_start, page_boundaries)
            if page_start is not None:
                metadata["page_start"] = page_start
            metadata["line_start"] = char_to_page_line(
                content, resolved_start, page_boundaries, page_start
            )

        if resolved_end is not None:
            end_pos = max(resolved_end - 1, 0)
            page_end = char_to_page(end_pos, page_boundaries)
            if page_end is not None:
                metadata["page_end"] = page_end
            metadata["line_end"] = char_to_page_line(
                content, end_pos, page_boundaries, page_end
            )

    for key in DOCUMENT_LEVEL_METADATA_KEYS:
        metadata.pop(key, None)
    return metadata
