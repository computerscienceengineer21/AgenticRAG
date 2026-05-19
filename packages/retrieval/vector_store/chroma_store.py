"""ChromaDB-backed vector index with BGE-M3 embeddings."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import chromadb
from chromadb.api.models.Collection import Collection

from packages.retrieval.embeddings.bge_m3 import BgeM3Embedder
from packages.shared.types import Chunk


class ChromaVectorStore:
    """
    Persists chunk embeddings in Chroma and runs similarity search.

    Attach to context as ``context.metadata["vector_store"]``.
    """

    def __init__(
        self,
        *,
        collection_name: str = "retrieval_chunks",
        persist_directory: str | Path = ".chroma",
        embedder: Optional[BgeM3Embedder] = None,
        model_name: str = "BAAI/bge-m3",
    ) -> None:
        self.collection_name = collection_name
        self.persist_directory = Path(persist_directory)
        self.embedder = embedder or BgeM3Embedder.get_shared(model_name=model_name)
        self._client = chromadb.PersistentClient(path=str(self.persist_directory))
        self._collection: Collection = self._client.get_or_create_collection(
            name=collection_name,
            metadata={"hnsw:space": "cosine"},
        )
        self._chunk_cache: Dict[str, Chunk] = {}

    @property
    def count(self) -> int:
        return self._collection.count()

    def reset(self) -> None:
        """Drop and recreate the collection."""
        self._client.delete_collection(self.collection_name)
        self._collection = self._client.get_or_create_collection(
            name=self.collection_name,
            metadata={"hnsw:space": "cosine"},
        )
        self._chunk_cache.clear()

    def index_chunks(
        self,
        chunks: List[Chunk],
        *,
        batch_size: int = 32,
        reset: bool = False,
    ) -> int:
        """Embed and upsert chunks into Chroma."""
        if reset:
            self.reset()
        if not chunks:
            return 0

        indexed = 0
        for start in range(0, len(chunks), batch_size):
            batch = chunks[start : start + batch_size]
            texts = [c.content for c in batch]
            embeddings = self.embedder.encode_documents(texts).tolist()
            ids = [c.id for c in batch]
            metadatas = [
                {
                    "document_id": c.document_id,
                    "chunk_index": c.chunk_index,
                    **{k: str(v) for k, v in (c.metadata or {}).items()},
                }
                for c in batch
            ]
            self._collection.upsert(
                ids=ids,
                embeddings=embeddings,
                documents=texts,
                metadatas=metadatas,
            )
            for chunk in batch:
                self._chunk_cache[chunk.id] = chunk
            indexed += len(batch)
        return indexed

    def search(self, query_text: str, top_k: int = 5) -> List[Tuple[Chunk, float]]:
        """Dense search using BGE-M3 query embedding."""
        if self.count == 0:
            return []

        query_embedding = self.embedder.encode_query(query_text).tolist()
        result = self._collection.query(
            query_embeddings=[query_embedding],
            n_results=min(top_k, self.count),
            include=["documents", "metadatas", "distances"],
        )

        ids = result["ids"][0] if result["ids"] else []
        distances = result["distances"][0] if result["distances"] else []
        documents = result["documents"][0] if result["documents"] else []
        metadatas = result["metadatas"][0] if result["metadatas"] else []

        ranked: List[Tuple[Chunk, float]] = []
        for chunk_id, distance, doc_text, meta in zip(ids, distances, documents, metadatas):
            chunk = self._chunk_cache.get(chunk_id)
            if chunk is None:
                chunk = Chunk(
                    id=chunk_id,
                    content=doc_text or "",
                    document_id=str(meta.get("document_id", chunk_id)),
                    chunk_index=int(meta.get("chunk_index", 0)),
                    metadata={k: v for k, v in meta.items() if k not in {"document_id", "chunk_index"}},
                )
            # Chroma cosine distance: lower is more similar; convert to similarity score
            score = 1.0 - float(distance) if distance is not None else 0.0
            ranked.append((chunk, score))
        return ranked
