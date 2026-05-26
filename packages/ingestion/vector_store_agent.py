"""Vector store persistence agent.

Pure executor: receives embedded chunks and upserts to a configured vector store.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional
import uuid

import structlog

from packages.core.agents.base import BaseAgent
from packages.core.agents.capability import AgentCapability
from packages.core.context import ExecutionContext
from packages.core.metrics import MetricsCollector
from packages.core.registry import ToolRegistry
from packages.observability.decorators import trace_agent
from packages.shared.types import AgentInput, AgentResult, Chunk

logger = structlog.get_logger(__name__)


class QdrantVectorStore:
    """Minimal Qdrant vector store for embedded chunk upserts."""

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

    def upsert_chunks(self, chunks: List[Chunk]) -> int:
        from qdrant_client.models import PointStruct  # type: ignore

        embedded = [c for c in chunks if c.embedding is not None]
        if not embedded:
            return 0

        dim = len(embedded[0].embedding)
        self._ensure_collection(dim)
        client = self._get_client()

        points = []
        for idx, chunk in enumerate(embedded):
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
                        "metadata": chunk.metadata,
                    },
                )
            )

        client.upsert(collection_name=self.collection_name, points=points)
        logger.info("qdrant_chunks_upserted", count=len(points), collection=self.collection_name)
        return len(points)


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
