"""Vector store persistence agent.

Pure executor: receives embedded chunks and upserts to a configured vector store.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple
import uuid

from opentelemetry import trace
import structlog

from packages.core.agents.base import BaseAgent
from packages.core.agents.capability import AgentCapability
from packages.core.context import ExecutionContext
from packages.core.metrics import MetricsCollector
from packages.core.registry import ToolRegistry
from packages.observability.attributes import SpanAttributes
from packages.observability.decorators import trace_agent
from packages.shared.types import AgentInput, AgentResult, Chunk

logger = structlog.get_logger(__name__)


class QdrantVectorStore:
    """Qdrant vector store for embedded chunk upserts and retrieval."""

    def __init__(self, url: str, collection_name: str, use_in_memory: bool = False) -> None:
        self.url = url if not use_in_memory else ":memory:"
        self.collection_name = collection_name
        self.use_in_memory = use_in_memory
        self._client = None

    def _get_client(self):
        if self._client is None:
            try:
                from qdrant_client import QdrantClient  # type: ignore
            except ImportError as exc:
                raise ImportError(
                    "qdrant-client is required for vector storage. Install with: pip install qdrant-client"
                ) from exc

            self._client = QdrantClient(":memory:") if self.use_in_memory else QdrantClient(url=self.url)
        return self._client

    def _ensure_collection(self, dim: int) -> None:
        from qdrant_client.models import Distance, VectorParams  # type: ignore

        client = self._get_client()
        collections = client.get_collections().collections
        exists = any(c.name == self.collection_name for c in collections)
        if not exists:
            client.create_collection(
                collection_name=self.collection_name,
                vectors_config=VectorParams(size=dim, distance=Distance.COSINE),
            )
            logger.info("qdrant_collection_created", collection=self.collection_name, dimension=dim)

    @property
    def count(self) -> int:
        client = self._get_client()
        collections = client.get_collections().collections
        exists = any(c.name == self.collection_name for c in collections)
        if not exists:
            return 0
        result = client.count(collection_name=self.collection_name, exact=True)
        return int(getattr(result, "count", 0) or 0)

    @staticmethod
    def _point_to_chunk(point: Any) -> Chunk:
        payload = getattr(point, "payload", {}) or {}
        metadata = dict(payload.get("metadata") or {})
        if payload.get("corpus_id") is not None:
            metadata.setdefault("corpus_id", str(payload["corpus_id"]))
        return Chunk(
            id=str(payload.get("chunk_id", "")),
            content=str(payload.get("content", "")),
            document_id=str(payload.get("document_id", "")),
            chunk_index=int(payload.get("chunk_index", 0) or 0),
            metadata=metadata,
        )

    def upsert_chunks(self, chunks: List[Chunk], *, batch_size: int = 128) -> int:
        from qdrant_client.models import PointStruct  # type: ignore

        embedded = [c for c in chunks if c.embedding is not None]
        if not embedded:
            return 0

        dim = len(embedded[0].embedding)
        self._ensure_collection(dim)
        client = self._get_client()

        points = []
        for chunk in embedded:
            # Qdrant point IDs must be uint or UUID; derive a stable UUID from chunk identity.
            point_id = uuid.uuid5(
                uuid.NAMESPACE_URL,
                f"{chunk.document_id}|{chunk.id}|{chunk.chunk_index}",
            )
            points.append(
                PointStruct(
                    id=str(point_id),
                    vector=chunk.embedding,
                    payload={
                        "chunk_id": chunk.id,
                        "content": chunk.content,
                        "document_id": chunk.document_id,
                        "chunk_index": chunk.chunk_index,
                        "corpus_id": chunk.metadata.get("corpus_id"),
                        "metadata": chunk.metadata,
                    },
                )
            )

        total = 0
        for start in range(0, len(points), batch_size):
            batch = points[start : start + batch_size]
            client.upsert(collection_name=self.collection_name, points=batch)
            total += len(batch)

        logger.info(
            "qdrant_chunks_upserted",
            count=total,
            collection=self.collection_name,
            batches=(len(points) + batch_size - 1) // batch_size,
        )
        return total

    def _build_filter(self, metadata_filters: Optional[Dict[str, Any]]) -> Any:
        if not metadata_filters:
            return None
        try:
            from qdrant_client.models import (  # type: ignore
                FieldCondition,
                Filter,
                MatchAny,
                MatchValue,
            )
        except ImportError:
            return None

        conditions = []
        for key, value in metadata_filters.items():
            if value is None:
                continue
            field_key = key if key in {"corpus_id", "document_id", "chunk_id", "chunk_index"} else f"metadata.{key}"
            if isinstance(value, (list, tuple, set)):
                values = [item for item in value if item is not None]
                if not values:
                    continue
                conditions.append(FieldCondition(key=field_key, match=MatchAny(any=list(values))))
            else:
                conditions.append(FieldCondition(key=field_key, match=MatchValue(value=value)))
        return Filter(must=conditions) if conditions else None

    def search(
        self,
        query_vector: List[float],
        *,
        top_k: int = 5,
        metadata_filters: Optional[Dict[str, Any]] = None,
    ) -> List[Tuple[Chunk, float]]:
        if not query_vector or self.count == 0:
            return []

        client = self._get_client()
        query_filter = self._build_filter(metadata_filters)
        try:
            points = client.search(
                collection_name=self.collection_name,
                query_vector=query_vector,
                query_filter=query_filter,
                limit=top_k,
                with_payload=True,
                with_vectors=False,
            )
        except AttributeError:
            response = client.query_points(
                collection_name=self.collection_name,
                query=query_vector,
                query_filter=query_filter,
                limit=top_k,
                with_payload=True,
                with_vectors=False,
            )
            points = getattr(response, "points", response)
        return [
            (self._point_to_chunk(point), float(getattr(point, "score", 0.0) or 0.0))
            for point in points
        ]

    def delete_by_document_id(self, document_id: str) -> int:
        """Delete all points whose payload ``document_id`` matches."""
        if not document_id.strip():
            return 0

        client = self._get_client()
        collections = client.get_collections().collections
        if not any(c.name == self.collection_name for c in collections):
            return 0

        from qdrant_client.models import FieldCondition, Filter, MatchValue  # type: ignore

        before = self.count
        client.delete(
            collection_name=self.collection_name,
            points_selector=Filter(
                must=[
                    FieldCondition(
                        key="document_id",
                        match=MatchValue(value=document_id),
                    )
                ]
            ),
        )
        after = self.count
        deleted = max(before - after, 0)
        logger.info(
            "qdrant_document_deleted",
            document_id=document_id,
            deleted=deleted,
            collection=self.collection_name,
        )
        return deleted


class VectorStoreAgent(BaseAgent):
    """Persist embedded chunks to a vector store (currently Qdrant)."""

    def __init__(
        self,
        tool_registry: ToolRegistry,
        metrics_collector: Optional[MetricsCollector] = None,
    ) -> None:
        super().__init__(
            name="VectorStoreAgent",
            capabilities=[
                AgentCapability(
                    name="vector_store_persistence",
                    supported_tasks=["upsert_qdrant"],
                )
            ],
            tool_registry=tool_registry,
            metrics_collector=metrics_collector,
        )

    @trace_agent(name="VectorStoreAgent")
    async def _execute_internal(
        self,
        input_data: AgentInput,
        context: ExecutionContext,
        tool: Optional[Any],
    ) -> AgentResult:
        chunks: List[Chunk] = input_data.data
        if not isinstance(chunks, list) or any(not isinstance(c, Chunk) for c in chunks):
            return AgentResult(success=False, data=None, error="VectorStoreAgent expects List[Chunk]")
        span = trace.get_current_span()
        if span and span.is_recording():
            span.set_attribute(SpanAttributes.INGESTION_EXECUTOR, "VectorStoreAgent")
            span.set_attribute(SpanAttributes.INGESTION_CHUNK_COUNT, len(chunks))
            if input_data.metadata.get("step_id"):
                span.set_attribute(SpanAttributes.PLAN_ID, str(input_data.metadata.get("plan_id", "")))
                span.set_attribute(SpanAttributes.PLAN_STEP_NAME, str(input_data.metadata.get("step_id", "")))
                span.set_attribute(SpanAttributes.PLAN_STEP_AGENT, str(input_data.metadata.get("step_agent", "")))

        backend = input_data.parameters.get("backend", "qdrant")
        if backend != "qdrant":
            return AgentResult(success=False, data=None, error=f"Unsupported vector store backend: {backend}")

        url = str(input_data.parameters.get("qdrant_url", "http://localhost:6333"))
        collection = str(input_data.parameters.get("qdrant_collection", "documents"))
        use_in_memory = bool(input_data.parameters.get("use_in_memory", False))

        try:
            store = QdrantVectorStore(url=url, collection_name=collection, use_in_memory=use_in_memory)
            count = store.upsert_chunks(chunks)
        except Exception as e:
            logger.error("vector_store_upsert_failed", error=str(e))
            return AgentResult(success=False, data=None, error=str(e))

        return AgentResult(
            success=True,
            data={"upserted": count},
            metadata={
                "backend": backend,
                "qdrant_url": url,
                "qdrant_collection": collection,
                "upserted": count,
            },
        )
