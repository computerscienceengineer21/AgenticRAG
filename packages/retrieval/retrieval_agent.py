"""Retrieval agent for document retrieval — instrumented with Phoenix tracing."""

import structlog
from typing import Any, Optional

from packages.core.agents.base import BaseAgent
from packages.core.agents.capability import AgentCapability
from packages.core.context import ExecutionContext
from packages.core.metrics import MetricsCollector
from packages.core.registry import StrategyRegistry, ToolRegistry
from packages.observability.attributes import SpanAttributes
from packages.observability.decorators import trace_agent, trace_retrieval
from packages.shared.types import AgentInput, AgentResult, Query, RetrievalResult

logger = structlog.get_logger(__name__)


class RetrievalAgent(BaseAgent):
    """
    Agent responsible for retrieving relevant documents.

    Supports multiple retrieval strategies:
    - Dense (vector similarity)
    - Sparse (BM25, TF-IDF)
    - Hybrid (dense + sparse)
    - Graph (knowledge graph)
    - ColBERT (late interaction)

    Every execution is traced to Phoenix with:
    - retrieval type and strategy
    - top_k, latency, number of results
    - retrieved chunk metadata and scores
    """

    def __init__(
        self,
        strategy_registry: StrategyRegistry,
        tool_registry: ToolRegistry,
        metrics_collector: Optional[MetricsCollector] = None,
    ) -> None:
        """Initialize retrieval agent."""
        capabilities = [
            AgentCapability(
                name="document_retrieval",
                supported_tasks=["dense_retrieval", "sparse_retrieval", "hybrid_retrieval"],
            )
        ]

        super().__init__(
            name="RetrievalAgent",
            capabilities=capabilities,
            tool_registry=tool_registry,
            metrics_collector=metrics_collector,
        )

        self.strategy_registry = strategy_registry

    @trace_agent(name="RetrievalAgent")
    async def _execute_internal(
        self,
        input_data: AgentInput,
        context: ExecutionContext,
        tool: Optional[Any],
    ) -> AgentResult:
        """Execute retrieval with tracing."""
        self.logger.info("retrieval_started")

        strategy_name = input_data.parameters.get("strategy", "dense")
        top_k = input_data.parameters.get("top_k", 10)

        try:
            strategy_class = self.strategy_registry.get_strategy("retrieval", strategy_name)
            strategy = strategy_class(config=input_data.parameters)
        except KeyError:
            return AgentResult(
                success=False,
                data=None,
                error=f"Retrieval strategy '{strategy_name}' not found",
            )

        try:
            retrieval_result = await strategy.execute(input_data.data, context)

            return AgentResult(
                success=True,
                data=retrieval_result,
                metadata={
                    "strategy": strategy_name,
                    "num_results": len(retrieval_result.chunks),
                    "top_k": top_k,
                },
            )
        except Exception as e:
            self.logger.error("retrieval_failed", error=str(e))
            return AgentResult(success=False, data=None, error=str(e))

    @trace_retrieval(retrieval_type="configurable", capture_chunks=True)
    async def retrieve(
        self,
        query: Query,
        strategy: str = "dense",
        top_k: int = 10,
        context: Optional[ExecutionContext] = None,
    ) -> RetrievalResult:
        """
        Retrieve relevant documents.

        Args:
            query:    Query object.
            strategy: Retrieval strategy name.
            top_k:    Number of results to return.
            context:  Optional execution context.

        Returns:
            RetrievalResult with chunks and scores.
        """
        context = context or ExecutionContext()

        input_data = AgentInput(
            data=query,
            parameters={"strategy": strategy, "top_k": top_k},
        )

        result = await self.execute(input_data, context)

        if not result.success:
            raise RuntimeError(f"Retrieval failed: {result.error}")

        return result.data
