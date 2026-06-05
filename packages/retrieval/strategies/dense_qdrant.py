"""Dense retrieval against Qdrant (BGE-M3 query embeddings)."""

from __future__ import annotations

from typing import Any, List, Tuple

from packages.core.context import ExecutionContext
from packages.ingestion.vector_store_agent import QdrantVectorStore
from packages.retrieval.strategies.base import RetrievalStrategy
from packages.shared.types import Chunk, Query, RetrievalResult

_DEFAULT_MODEL = "BAAI/bge-m3"


class QdrantDenseRetrieval(RetrievalStrategy):
    """Semantic search via BGE-M3 embeddings stored in Qdrant."""

    def __init__(self, config: dict) -> None:
        super().__init__(config)
        self.name = "dense_qdrant"
        self._model_name = str(config.get("embedding_model", _DEFAULT_MODEL))
        self._model: Any = None

    def _encode_query(self, text: str) -> List[float]:
        """Match ingest EmbeddingAgent (sentence-transformers + normalized vectors)."""
        if self._model is None:
            try:
                from sentence_transformers import SentenceTransformer
            except ImportError as exc:
                raise ImportError(
                    "sentence-transformers is required for Qdrant dense retrieval. "
                    "Install with: pip install sentence-transformers"
                ) from exc
            self._model = SentenceTransformer(
                self._model_name,
                trust_remote_code=True,
            )
        vector = self._model.encode(
            [text],
            normalize_embeddings=True,
            convert_to_numpy=True,
        )[0]
        return vector.tolist()

    def _vector_store(self, context: ExecutionContext) -> QdrantVectorStore:
        store = context.get_metadata("vector_store")
        if store is None:
            raise ValueError(
                "No vector_store in context. Set context.metadata['vector_store'] "
                "to a QdrantVectorStore (upsert chunks after ingest)."
            )
        if not isinstance(store, QdrantVectorStore):
            raise TypeError("context.metadata['vector_store'] must be a QdrantVectorStore")
        if store.count == 0:
            raise ValueError("Qdrant collection is empty; run VectorStoreAgent after ingest.")
        return store

    async def execute(self, input_data: Query, context: ExecutionContext) -> RetrievalResult:
        store = self._vector_store(context)
        query_vector = self._encode_query(input_data.text)
        ranked: List[Tuple[Chunk, float]] = store.search(query_vector, top_k=self.top_k)
        return self._build_result(
            ranked,
            strategy=self.name,
            extra_metadata={
                "embedding_model": self._model_name,
                "vector_store": "qdrant",
                "collection": store.collection_name,
            },
        )
