"""Dense retrieval with BGE-M3 embeddings stored in ChromaDB."""

from __future__ import annotations

from typing import List, Tuple

from packages.core.context import ExecutionContext
from packages.retrieval.strategies.base import RetrievalStrategy
from packages.retrieval.vector_store.chroma_store import ChromaVectorStore
from packages.shared.types import Chunk, Query, RetrievalResult


class BgeM3DenseRetrieval(RetrievalStrategy):
    """Semantic search via BAAI/bge-m3 + Chroma vector store."""

    def __init__(self, config: dict) -> None:
        super().__init__(config)
        self.name = "dense_bge_m3"

    def _vector_store(self, context: ExecutionContext) -> ChromaVectorStore:
        store = context.get_metadata("vector_store")
        if store is None:
            raise ValueError(
                "No vector_store in context. Set context.metadata['vector_store'] "
                "to a ChromaVectorStore (index chunks first)."
            )
        if not isinstance(store, ChromaVectorStore):
            raise TypeError("context.metadata['vector_store'] must be a ChromaVectorStore")
        if store.count == 0:
            raise ValueError("ChromaVectorStore is empty; call index_chunks() before retrieval.")
        return store

    async def execute(self, input_data: Query, context: ExecutionContext) -> RetrievalResult:
        store = self._vector_store(context)
        ranked: List[Tuple[Chunk, float]] = store.search(input_data.text, top_k=self.top_k)
        return self._build_result(
            ranked,
            strategy=self.name,
            extra_metadata={
                "embedding_model": "BAAI/bge-m3",
                "vector_store": "chromadb",
            },
        )
