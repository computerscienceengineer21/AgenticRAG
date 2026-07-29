"""Raw corpus loading helpers for scripts and offline benchmarks."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, List, Union

from packages.shared.types import Chunk, Document


def load_documents_from_raw_path(path: Union[str, Path]) -> List[Document]:
    """Load text or JSON documents from a file or directory."""
    raw_path = Path(path)
    if raw_path.is_dir():
        return _load_documents_from_dir(raw_path)
    if raw_path.suffix.lower() == ".json":
        return _load_documents_from_json(raw_path)
    return [Document(id=raw_path.stem, content=raw_path.read_text(encoding="utf-8"))]


def chunk_documents(
    documents: List[Document],
    *,
    chunk_size: int = 500,
    chunk_overlap: int = 50,
) -> List[Chunk]:
    """Split raw documents into simple paragraph-based chunks."""
    chunks: List[Chunk] = []
    for document in documents:
        chunks.extend(
            _chunk_text(
                document.id,
                document.content,
                document.metadata or {},
                chunk_size,
                chunk_overlap,
            )
        )
    return chunks


def load_chunks_from_raw_path(
    path: Union[str, Path],
    *,
    chunk_size: int = 500,
    chunk_overlap: int = 50,
) -> List[Chunk]:
    """Load and chunk documents from a raw path."""
    return chunk_documents(
        load_documents_from_raw_path(path),
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )


def _chunk_text(
    document_id: str,
    content: str,
    metadata: dict[str, Any],
    chunk_size: int,
    chunk_overlap: int,
) -> List[Chunk]:
    paragraphs = [paragraph.strip() for paragraph in content.split("\n\n") if paragraph.strip()]
    if not paragraphs:
        paragraphs = [content] if content.strip() else []

    chunks: List[Chunk] = []
    buffer = ""
    index = 0

    def flush() -> None:
        nonlocal buffer, index
        if not buffer.strip():
            return
        chunks.append(
            Chunk(
                id=f"{document_id}::{index}",
                content=buffer.strip(),
                document_id=document_id,
                chunk_index=index,
                metadata=dict(metadata),
            )
        )
        index += 1
        buffer = ""

    for paragraph in paragraphs:
        if len(buffer) + len(paragraph) + 2 <= chunk_size:
            buffer = f"{buffer}\n\n{paragraph}".strip() if buffer else paragraph
        else:
            flush()
            if len(paragraph) <= chunk_size:
                buffer = paragraph
            else:
                start = 0
                while start < len(paragraph):
                    end = min(start + chunk_size, len(paragraph))
                    chunks.append(
                        Chunk(
                            id=f"{document_id}::{index}",
                            content=paragraph[start:end],
                            document_id=document_id,
                            chunk_index=index,
                            metadata=dict(metadata),
                        )
                    )
                    index += 1
                    start = max(end - chunk_overlap, end)
                buffer = ""

    flush()
    return chunks


def _load_documents_from_dir(directory: Path) -> List[Document]:
    documents: List[Document] = []
    for file_path in sorted(directory.glob("**/*")):
        if not file_path.is_file():
            continue
        if file_path.suffix.lower() not in {".txt", ".md", ".json"}:
            continue
        if file_path.suffix.lower() == ".json":
            documents.extend(_documents_from_json_payload(json.loads(file_path.read_text(encoding="utf-8"))))
        else:
            documents.append(
                Document(
                    id=file_path.stem,
                    content=file_path.read_text(encoding="utf-8"),
                    source=str(file_path),
                )
            )
    return documents


def _load_documents_from_json(path: Path) -> List[Document]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    return _documents_from_json_payload(payload)


def _documents_from_json_payload(payload: Any) -> List[Document]:
    if isinstance(payload, list):
        items = payload
    elif isinstance(payload, dict) and "documents" in payload:
        items = payload["documents"]
    else:
        raise ValueError('JSON must be a list of documents or {"documents": [...]}')

    documents: List[Document] = []
    for index, item in enumerate(items):
        if isinstance(item, str):
            documents.append(Document(id=f"doc-{index}", content=item))
            continue
        if isinstance(item, dict):
            document_id = str(item.get("id", f"doc-{index}"))
            content = item.get("content") or item.get("text", "")
            documents.append(
                Document(
                    id=document_id,
                    content=content,
                    metadata=item.get("metadata", {}),
                    source=item.get("source"),
                )
            )
            continue
        raise ValueError(f"Unsupported document entry: {item!r}")
    return documents
