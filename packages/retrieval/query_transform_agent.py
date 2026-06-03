"""
Backward-compatible re-export shim.

The QueryTransformAgent has been moved to the
``packages.retrieval.query_transform`` package.

This module re-exports the public surface so that existing imports
(e.g. in di_container.py) continue to work without modification.
"""

from packages.retrieval.query_transform.agent import QueryTransformAgent
from packages.retrieval.query_transform.schemas import (
    QueryTransformConfig,
    QueryTransformInput,
    QueryTransformOutput,
)

__all__ = [
    "QueryTransformAgent",
    "QueryTransformConfig",
    "QueryTransformInput",
    "QueryTransformOutput",
]
"""Query transformation agent — instrumented with Phoenix tracing."""

import structlog
from typing import Any, List, Optional

from packages.core.agents.base import BaseAgent
from packages.core.agents.capability import AgentCapability
from packages.core.context import ExecutionContext
from packages.core.metrics import MetricsCollector
from packages.core.registry import StrategyRegistry, ToolRegistry
from packages.observability.attributes import SpanAttributes
from packages.observability.decorators import trace_agent
from packages.shared.types import AgentInput, AgentResult, Query

logger = structlog.get_logger(__name__)


class QueryTransformAgent(BaseAgent):
    """
    Agent responsible for query transformation.

    Supports multiple transformation strategies:
    - HyDE (Hypothetical Document Embeddings)
    - Multi-Query (generate multiple query variations)
    - Step-Back (generate broader queries)
    - Query Decomposition (break complex queries)

    Every execution is traced to Phoenix with:
    - original query text
    - strategy used
    - number of transformed queries produced
    - latency and success status
    """

    def __init__(
        self,
        strategy_registry: StrategyRegistry,
        tool_registry: ToolRegistry,
        metrics_collector: Optional[MetricsCollector] = None,
    ) -> None:
        """Initialize query transform agent."""
        capabilities = [
            AgentCapability(
                name="query_transformation",
                supported_tasks=["hyde", "multi_query", "step_back", "decomposition"],
            )
        ]

        super().__init__(
            name="QueryTransformAgent",
            capabilities=capabilities,
            tool_registry=tool_registry,
            metrics_collector=metrics_collector,
        )

        self.strategy_registry = strategy_registry

    @trace_agent(name="QueryTransformAgent")
    async def _execute_internal(
        self,
        input_data: AgentInput,
        context: ExecutionContext,
        tool: Optional[Any],
    ) -> AgentResult:
        """Execute query transformation with tracing."""
        self.logger.info("query_transform_started")

        strategy_name = input_data.parameters.get("strategy", "multi_query")

        # Attach query text to current span via manager if available
        try:
            from packages.observability.manager import get_observability_manager
            from opentelemetry import trace as otel_trace

            manager = get_observability_manager()
            current_span = otel_trace.get_current_span()
            if current_span and current_span.is_recording():
                query_data = input_data.data
                query_text = (
                    query_data.text
                    if hasattr(query_data, "text")
                    else str(query_data)
                )
                current_span.set_attribute(
                    SpanAttributes.RAG_QUERY_ORIGINAL,
                    manager.redactor.redact(SpanAttributes.RAG_QUERY_ORIGINAL, query_text),
                )
                current_span.set_attribute(
                    SpanAttributes.RAG_QUERY_RETRIEVAL_STRATEGY, strategy_name
                )
        except Exception:
            pass  # Tracing must never break business logic

        try:
            strategy_class = self.strategy_registry.get_strategy(
                "query_transform", strategy_name
            )
            strategy = strategy_class(config=input_data.parameters)
        except KeyError:
            return AgentResult(
                success=False,
                data=None,
                error=f"Query transform strategy '{strategy_name}' not found",
            )

        try:
            transformed_queries = await strategy.execute(input_data.data, context)

            # Attach output to span
            try:
                from opentelemetry import trace as otel_trace
                import json

                current_span = otel_trace.get_current_span()
                if current_span and current_span.is_recording():
                    rewritten_queries = [
                        q.text if hasattr(q, "text") else str(q)
                        for q in transformed_queries[:5]
                    ]
                    current_span.set_attribute(
                        SpanAttributes.RAG_QUERY_REWRITTEN,
                        json.dumps(rewritten_queries),
                    )
                    current_span.set_attribute(
                        SpanAttributes.RAG_QUERY_DECOMPOSED,
                        json.dumps(rewritten_queries),
                    )
                    
                    # Track rewrite quality metrics
                    num_queries = len(transformed_queries)
                    unique_queries = len(set(rewritten_queries))
                    diversity_score = unique_queries / max(num_queries, 1)
                    current_span.set_attribute(
                        "rag.query.rewrite_quality.diversity_score",
                        round(diversity_score, 4),
                    )
                    current_span.set_attribute(
                        "rag.query.rewrite_quality.count",
                        num_queries,
                    )
            except Exception:
                pass

            return AgentResult(
                success=True,
                data=transformed_queries,
                metadata={
                    "strategy": strategy_name,
                    "num_queries": len(transformed_queries),
                },
            )
        except Exception as e:
            self.logger.error("query_transform_failed", error=str(e))
            return AgentResult(success=False, data=None, error=str(e))

    async def rewrite_query(
        self,
        query: Query,
        strategy: str = "multi_query",
        context: Optional[ExecutionContext] = None,
    ) -> List[Query]:
        """
        Rewrite query using transformation strategy.

        Args:
            query:    Original query.
            strategy: Transformation strategy name.
            context:  Optional execution context.

        Returns:
            List of transformed queries.
        """
        context = context or ExecutionContext()

        input_data = AgentInput(
            data=query,
            parameters={"strategy": strategy},
        )

        result = await self.execute(input_data, context)

        if not result.success:
            raise RuntimeError(f"Query transformation failed: {result.error}")

        return result.data
