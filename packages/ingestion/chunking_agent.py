"""Chunking agent as a pure chunker executor.

This agent executes the strategy assigned by the planner/orchestrator.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

import structlog
from opentelemetry import trace
from packages.core.agents.base import BaseAgent
from packages.core.agents.capability import AgentCapability
from packages.core.context import ExecutionContext
from packages.core.metrics import MetricsCollector
from packages.core.registry import StrategyRegistry, ToolRegistry
from packages.observability.attributes import SpanAttributes
from packages.observability.decorators import trace_agent, trace_ingestion
from packages.shared.types import AgentInput, AgentResult, Chunk, Document

logger = structlog.get_logger(__name__)


def _chunks_for_indexing(chunks: List[Chunk]) -> List[Chunk]:
    """Drop hierarchical parent chunks marked as non-indexable."""
    if not chunks:
        return chunks
    if any(chunk.metadata.get("should_index") is False for chunk in chunks):
        return [chunk for chunk in chunks if chunk.metadata.get("should_index", True)]
    return chunks


class ChunkingAgent(BaseAgent):
    """
    Executes assigned chunking strategy from the registry.
        Supported chunking strategies:
    - Fixed: Low entropy narrative documents
    - Late Chunking: Medium entropy narrative documents
    - Semantic: High entropy narrative documents
    - Structure-Aware: Structured documents (tables, financial statements)
    - Hierarchical: Semi-structured documents (mixed content)
    
    Tools:
    - classify_document: Classify document type
    - calculate_entropy: Calculate document entropy
    - chunk_fixed: Fixed-size chunking
    - chunk_late: Late chunking with paragraph awareness
    - chunk_semantic: Semantic chunking with embeddings
    - chunk_structure_aware: Structure-aware chunking for tables
    - chunk_hierarchical: Hierarchical parent-child chunking
    """

    def __init__(
        self,
        strategy_registry: StrategyRegistry,
        tool_registry: ToolRegistry,
        metrics_collector: Optional[MetricsCollector] = None,
        use_llm_classifier: bool = False,
    ) -> None:
        capabilities = [
            AgentCapability(
                name="document_chunking",
                supported_tasks=["execute_chunker_strategy"],
            )
        ]

        super().__init__(
            name="ChunkingAgent",
            capabilities=capabilities,
            tool_registry=tool_registry,
            metrics_collector=metrics_collector,
        )

        self.strategy_registry = strategy_registry

    @staticmethod
    def _set_span_attr(key: str, value: Any) -> None:
        span = trace.get_current_span()
        if span and span.is_recording():
            span.set_attribute(key, value)

    @trace_agent(name="ChunkingAgent")
    async def _execute_internal(
        self,
        input_data: AgentInput,
        context: ExecutionContext,
        tool: Optional[Any],
    ) -> AgentResult:
        strategy_name = input_data.parameters.get("strategy")
        if not isinstance(strategy_name, str) or not strategy_name.strip():
            return AgentResult(
                success=False,
                data=None,
                error="Planner must provide chunking strategy in parameters['strategy']",
            )

        documents: List[Document] = input_data.data
        if not isinstance(documents, list) or any(not isinstance(d, Document) for d in documents):
            return AgentResult(success=False, data=None, error="Chunking input must be List[Document]")
        self._set_span_attr(SpanAttributes.INGESTION_EXECUTOR, "ChunkingAgent")
        self._set_span_attr(SpanAttributes.INGESTION_EXECUTED_STRATEGY, strategy_name)
        self._set_span_attr(SpanAttributes.INGESTION_CHUNKING_STRATEGY, strategy_name)
        self._set_span_attr(SpanAttributes.INGESTION_DOCUMENT_COUNT, len(documents))
        if input_data.metadata.get("step_id"):
            self._set_span_attr(SpanAttributes.PLAN_ID, str(input_data.metadata.get("plan_id", "")))
            self._set_span_attr(SpanAttributes.PLAN_STEP_NAME, str(input_data.metadata.get("step_id", "")))
            self._set_span_attr(SpanAttributes.PLAN_STEP_AGENT, str(input_data.metadata.get("step_agent", "")))

        # Try the selected strategy, then the remaining candidates. A chunker can
        # fail for reasons that have nothing to do with the document — semantic
        # chunking needs the embedding service — and losing an entire ingestion to
        # that is worse than chunking it a slightly different way.
        fallbacks = [
            name
            for name in (input_data.parameters.get("fallback_chunkers") or [])
            if isinstance(name, str) and name != strategy_name
        ]
        attempts = [strategy_name, *fallbacks]
        errors: List[str] = []
        chunks: Optional[List[Chunk]] = None
        used_strategy = strategy_name

        for candidate in attempts:
            try:
                strategy_class = self.strategy_registry.get_strategy("chunking", candidate)
                strategy = strategy_class(config=input_data.parameters)
                produced: List[Chunk] = await strategy.execute(documents, context)
                chunks = _chunks_for_indexing(produced)
                used_strategy = candidate
                if candidate != strategy_name:
                    logger.warning(
                        "chunking_strategy_fell_back",
                        requested=strategy_name,
                        used=candidate,
                        errors=errors,
                    )
                break
            except KeyError:
                errors.append(f"{candidate}: not found")
            except Exception as exc:  # strategy-specific execution errors
                errors.append(f"{candidate}: {exc}")

        if chunks is None:
            return AgentResult(
                success=False,
                data=None,
                error=f"All chunking strategies failed ({'; '.join(errors)})",
            )
        strategy_name = used_strategy

        for chunk in chunks:
            chunk.metadata.setdefault("chunker_executor", "ChunkingAgent")
            chunk.metadata.setdefault("resolved_chunker_registry_key", strategy_name)
        self._set_span_attr(SpanAttributes.INGESTION_CHUNK_COUNT, len(chunks))

        return AgentResult(
            success=True,
            data=chunks,
            metadata={
                "strategy": strategy_name,
                "num_chunks": len(chunks),
                "num_documents": len(documents),
            },
        )

    @trace_ingestion()
    async def chunk(
        self,
        documents: List[Document],
        strategy: str,
        chunk_size: int = 512,
        context: Optional[ExecutionContext] = None,
    ) -> List[Chunk]:
        context = context or ExecutionContext()
        result = await self.execute(
            AgentInput(
                data=documents,
                parameters={
                    "strategy": strategy,
                    "chunk_size": chunk_size,
                },
            ),
            context,
        )

        if not result.success:
            raise RuntimeError(f"Chunking failed: {result.error}")

        return result.data
