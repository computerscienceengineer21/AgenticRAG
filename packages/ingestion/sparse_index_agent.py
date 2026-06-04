"""Persist chunk text to Elasticsearch for BM25 sparse retrieval."""

from __future__ import annotations

from typing import Any, List, Optional

import structlog

from packages.core.agents.base import BaseAgent
from packages.core.agents.capability import AgentCapability
from packages.core.context import ExecutionContext
from packages.core.metrics import MetricsCollector
from packages.core.registry import ToolRegistry
from packages.observability.decorators import trace_agent
from packages.retrieval.sparse_store.elasticsearch_store import ElasticsearchSparseStore
from packages.shared.types import AgentInput, AgentResult, Chunk

logger = structlog.get_logger(__name__)


class SparseIndexAgent(BaseAgent):
    """
    Index chunk text into Elasticsearch (parallel to Qdrant vector upsert).

    Does not modify vector stores or embeddings.
    """

    def __init__(
        self,
        tool_registry: ToolRegistry,
        metrics_collector: Optional[MetricsCollector] = None,
    ) -> None:
        super().__init__(
            name="SparseIndexAgent",
            capabilities=[
                AgentCapability(
                    name="sparse_index_persistence",
                    supported_tasks=["index_elasticsearch"],
                )
            ],
            tool_registry=tool_registry,
            metrics_collector=metrics_collector,
        )

    @trace_agent(name="SparseIndexAgent")
    async def _execute_internal(
        self,
        input_data: AgentInput,
        context: ExecutionContext,
        tool: Optional[Any],
    ) -> AgentResult:
        chunks: List[Chunk] = input_data.data
        if not isinstance(chunks, list) or any(not isinstance(c, Chunk) for c in chunks):
            return AgentResult(
                success=False,
                data=None,
                error="SparseIndexAgent expects List[Chunk]",
            )

        url = str(input_data.parameters.get("elasticsearch_url", "http://localhost:9200"))
        index_name = str(input_data.parameters.get("elasticsearch_index", "chunks"))
        reset_index = bool(input_data.parameters.get("reset_index", False))

        try:
            store = ElasticsearchSparseStore(url=url, index_name=index_name)
            if reset_index:
                store.ensure_index(delete_existing=True)
            count = store.index_chunks(chunks)
        except Exception as e:
            logger.error("sparse_index_failed", error=str(e))
            return AgentResult(success=False, data=None, error=str(e))

        return AgentResult(
            success=True,
            data={"indexed": count},
            metadata={
                "backend": "elasticsearch",
                "elasticsearch_url": url,
                "elasticsearch_index": index_name,
                "indexed": count,
            },
        )
