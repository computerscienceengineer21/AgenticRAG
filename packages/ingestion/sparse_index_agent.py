"""Persist chunk text to Elasticsearch for BM25 sparse retrieval."""

from __future__ import annotations

from typing import Any, List, Optional

from opentelemetry import trace
import structlog

from packages.core.agents.base import BaseAgent
from packages.core.agents.capability import AgentCapability
from packages.core.context import ExecutionContext
from packages.core.metrics import MetricsCollector
from packages.core.registry import ToolRegistry
from packages.observability.attributes import SpanAttributes
from packages.observability.decorators import trace_agent
from packages.retrieval.sparse_store.elasticsearch_store import ElasticsearchSparseStore
from packages.shared.config import get_settings
from packages.shared.types import AgentInput, AgentResult, Chunk

logger = structlog.get_logger(__name__)


class SparseIndexAgent(BaseAgent):
    """
    Index chunk text into Elasticsearch (parallel to Qdrant vector upsert).

    Connection settings are read from ``.env`` via :func:`get_settings` only.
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
        span = trace.get_current_span()
        if span and span.is_recording():
            span.set_attribute(SpanAttributes.INGESTION_EXECUTOR, "SparseIndexAgent")
            span.set_attribute(SpanAttributes.INGESTION_CHUNK_COUNT, len(chunks))
            if input_data.metadata.get("step_id"):
                span.set_attribute(SpanAttributes.PLAN_ID, str(input_data.metadata.get("plan_id", "")))
                span.set_attribute(SpanAttributes.PLAN_STEP_NAME, str(input_data.metadata.get("step_id", "")))
                span.set_attribute(SpanAttributes.PLAN_STEP_AGENT, str(input_data.metadata.get("step_agent", "")))

        es = get_settings().elasticsearch
        try:
            store = ElasticsearchSparseStore.from_settings()
            if es.reset_index:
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
                "elasticsearch_url": es.url,
                "elasticsearch_index": es.index_name,
                "indexed": count,
            },
        )
