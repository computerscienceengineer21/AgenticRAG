"""In-memory corpus for retrieval smoke tests and raw-data benchmarks."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Dict, List, Union

from packages.shared.types import Chunk, Document


class InMemoryCorpusStore:
    """
    Holds chunks in memory and builds simple term statistics for sparse retrieval.

    Pass an instance via ``ExecutionContext.metadata["corpus"]``.
    """

    def __init__(self, chunks: List[Chunk] | None = None) -> None:
        self.chunks: List[Chunk] = list(chunks or [])
        self._doc_freq: Dict[str, int] = {}
        self._avg_doc_len: float = 0.0
        if self.chunks:
            self._rebuild_stats()

    def _rebuild_stats(self) -> None:
        self._doc_freq.clear()
        total_len = 0
        for chunk in self.chunks:
            tokens = self.tokenize(chunk.content)
            total_len += len(tokens)
            for term in set(tokens):
                self._doc_freq[term] = self._doc_freq.get(term, 0) + 1
        n = len(self.chunks) or 1
        self._avg_doc_len = total_len / n

    @staticmethod
    def tokenize(text: str) -> List[str]:
        return re.findall(r"[a-z0-9]+", text.lower())

    @property
    def document_frequency(self) -> Dict[str, int]:
        return self._doc_freq

    @property
    def avg_doc_len(self) -> float:
        return self._avg_doc_len

    @property
    def num_docs(self) -> int:
        return len(self.chunks)

    def add_chunks(self, chunks: List[Chunk]) -> None:
        self.chunks.extend(chunks)
        self._rebuild_stats()

    @classmethod
    def from_documents(
        cls,
        documents: List[Document],
        *,
        chunk_size: int = 500,
        chunk_overlap: int = 50,
    ) -> "InMemoryCorpusStore":
        chunks: List[Chunk] = []
        for doc in documents:
            chunks.extend(cls._chunk_text(doc.id, doc.content, chunk_size, chunk_overlap))
        return cls(chunks)

    @classmethod
    def from_raw_path(cls, path: Union[str, Path]) -> "InMemoryCorpusStore":
        path = Path(path)
        if path.is_dir():
            documents = cls._load_documents_from_dir(path)
        elif path.suffix == ".json":
            documents = cls._load_documents_from_json(path)
        else:
            documents = [Document(id=path.stem, content=path.read_text(encoding="utf-8"))]
        return cls.from_documents(documents)

    @staticmethod
    def _chunk_text(
        document_id: str,
        content: str,
        chunk_size: int,
        chunk_overlap: int,
    ) -> List[Chunk]:
        paragraphs = [p.strip() for p in content.split("\n\n") if p.strip()]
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
                )
            )
            index += 1
            buffer = ""

        for para in paragraphs:
            if len(buffer) + len(para) + 2 <= chunk_size:
                buffer = f"{buffer}\n\n{para}".strip() if buffer else para
            else:
                flush()
                if len(para) <= chunk_size:
                    buffer = para
                else:
                    start = 0
                    while start < len(para):
                        end = min(start + chunk_size, len(para))
                        chunks.append(
                            Chunk(
                                id=f"{document_id}::{index}",
                                content=para[start:end],
                                document_id=document_id,
                                chunk_index=index,
                            )
                        )
                        index += 1
                        start = max(end - chunk_overlap, end)
                    buffer = ""

        flush()
        return chunks

    @staticmethod
    def _load_documents_from_dir(directory: Path) -> List[Document]:
        documents: List[Document] = []
        for file_path in sorted(directory.glob("**/*")):
            if not file_path.is_file():
                continue
            if file_path.suffix.lower() not in {".txt", ".md", ".json"}:
                continue
            if file_path.suffix.lower() == ".json":
                documents.extend(InMemoryCorpusStore._documents_from_json_payload(json.loads(file_path.read_text())))
            else:
                documents.append(
                    Document(id=file_path.stem, content=file_path.read_text(encoding="utf-8"), source=str(file_path))
                )
        return documents

    @staticmethod
    def _load_documents_from_json(path: Path) -> List[Document]:
        payload = json.loads(path.read_text(encoding="utf-8"))
        return InMemoryCorpusStore._documents_from_json_payload(payload)

    @staticmethod
    def _documents_from_json_payload(payload: Any) -> List[Document]:
        if isinstance(payload, list):
            items = payload
        elif isinstance(payload, dict) and "documents" in payload:
            items = payload["documents"]
        else:
            raise ValueError("JSON must be a list of documents or {\"documents\": [...]}")

        documents: List[Document] = []
        for i, item in enumerate(items):
            if isinstance(item, str):
                documents.append(Document(id=f"doc-{i}", content=item))
            elif isinstance(item, dict):
                doc_id = str(item.get("id", f"doc-{i}"))
                content = item.get("content") or item.get("text", "")
                documents.append(
                    Document(
                        id=doc_id,
                        content=content,
                        metadata=item.get("metadata", {}),
                        source=item.get("source"),
                    )
                )
            else:
                raise ValueError(f"Unsupported document entry: {item!r}")
        return documents
