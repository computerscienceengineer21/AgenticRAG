"""Reranking agent for result reranking — instrumented with Phoenix tracing."""

import structlog
from typing import Any, Optional

from packages.core.agents.base import BaseAgent
from packages.core.agents.capability import AgentCapability
from packages.core.context import ExecutionContext
from packages.core.metrics import MetricsCollector
from packages.core.registry import StrategyRegistry, ToolRegistry
from packages.observability.attributes import SpanAttributes
from packages.observability.decorators import trace_agent, trace_reranker
from packages.shared.types import AgentInput, AgentResult, RetrievalResult

logger = structlog.get_logger(__name__)


class ReRankingAgent(BaseAgent):
    """
    Agent responsible for reranking retrieval results.

    Supports multiple reranking strategies:
    - Cross-Encoder (BERT-based reranking)
    - LLM (LLM-based reranking)
    - ColBERT (late interaction reranking)
    - FlashRank (fast reranking)

    Every execution is traced to Phoenix with:
    - reranker type and model
    - input/output chunk counts
    - rerank scores
    - latency
    """

    def __init__(
        self,
        strategy_registry: StrategyRegistry,
        tool_registry: ToolRegistry,
        metrics_collector: Optional[MetricsCollector] = None,
    ) -> None:
        """Initialize reranking agent."""
        capabilities = [
            AgentCapability(
                name="result_reranking",
                supported_tasks=["cross_encoder", "llm_rerank", "colbert_rerank"],
            )
        ]

        super().__init__(
            name="ReRankingAgent",
            capabilities=capabilities,
            tool_registry=tool_registry,
            metrics_collector=metrics_collector,
        )

        self.strategy_registry = strategy_registry

    @trace_agent(name="ReRankingAgent")
    async def _execute_internal(
        self,
        input_data: AgentInput,
        context: ExecutionContext,
        tool: Optional[Any],
    ) -> AgentResult:
        """Execute reranking with tracing."""
        self.logger.info("reranking_started")

        strategy_name = input_data.parameters.get("strategy", "cross_encoder")

        try:
            strategy_class = self.strategy_registry.get_strategy("reranking", strategy_name)
            strategy = strategy_class(config=input_data.parameters)
        except KeyError:
            return AgentResult(
                success=False,
                data=None,
                error=f"Reranking strategy '{strategy_name}' not found",
            )

        try:
            reranked_result = await strategy.execute(input_data.data, context)

            return AgentResult(
                success=True,
                data=reranked_result,
                metadata={"strategy": strategy_name},
            )
        except Exception as e:
            self.logger.error("reranking_failed", error=str(e))
            return AgentResult(success=False, data=None, error=str(e))

    @trace_reranker(reranker_type="configurable")
    async def rerank(
        self,
        retrieval_result: RetrievalResult,
        strategy: str = "cross_encoder",
        context: Optional[ExecutionContext] = None,
    ) -> RetrievalResult:
        """
        Rerank retrieval results.

        Args:
            retrieval_result: Initial retrieval results.
            strategy:         Reranking strategy name.
            context:          Optional execution context.

        Returns:
            Reranked retrieval results.
        """
        context = context or ExecutionContext()

        input_data = AgentInput(
            data=retrieval_result,
            parameters={"strategy": strategy},
        )

        result = await self.execute(input_data, context)

        if not result.success:
            raise RuntimeError(f"Reranking failed: {result.error}")

        return result.data
