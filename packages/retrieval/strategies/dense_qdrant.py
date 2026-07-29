"""Dense retrieval against Qdrant (BGE-M3 query embeddings)."""

from __future__ import annotations

from typing import Any, Dict, List, Tuple

from packages.core.context import ExecutionContext
from packages.ingestion.vector_store_agent import QdrantVectorStore
from packages.retrieval.embeddings.bge_m3 import BgeM3Embedder
from packages.retrieval.strategies.base import RetrievalStrategy
from packages.shared.types import Chunk, Query, RetrievalResult

_DEFAULT_MODEL = "bge-m3"
_MODEL_CACHE: Dict[str, Any] = {}


def get_or_load_embedding_model(model_name: str) -> Any:
    model = _MODEL_CACHE.get(model_name)
    if model is None:
        model = BgeM3Embedder.get_shared(model_name=model_name)
        _MODEL_CACHE[model_name] = model
    return model


class QdrantDenseRetrieval(RetrievalStrategy):
    """Semantic search via BGE-M3 embeddings stored in Qdrant."""

    def __init__(self, config: dict) -> None:
        super().__init__(config)
        self.name = "dense_qdrant"
        self._model_name = str(config.get("embedding_model", _DEFAULT_MODEL))

    def _encode_query(self, text: str) -> List[float]:
        """Match ingest EmbeddingAgent embeddings for query search."""
        model = get_or_load_embedding_model(self._model_name)
        vector = model.encode_query(text)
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
        filters = (input_data.metadata or {}).get("metadata_filters")
        ranked: List[Tuple[Chunk, float]] = store.search(
            query_vector,
            top_k=self.top_k,
            metadata_filters=filters if isinstance(filters, dict) else None,
        )
        return self._build_result(
            ranked,
            strategy=self.name,
            extra_metadata={
                "embedding_model": self._model_name,
                "vector_store": "qdrant",
                "collection": store.collection_name,
            },
        )
