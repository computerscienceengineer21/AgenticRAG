"""Query transformation agent."""

import structlog
from typing import Any, List, Optional

from packages.core.agents.base import BaseAgent
from packages.core.agents.capability import AgentCapability
from packages.core.context import ExecutionContext
from packages.core.metrics import MetricsCollector
from packages.core.registry import ToolRegistry, StrategyRegistry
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

    async def _execute_internal(
        self,
        input_data: AgentInput,
        context: ExecutionContext,
        tool: Optional[Any],
    ) -> AgentResult:
        """Execute query transformation."""
        self.logger.info("query_transform_started")
        
        strategy_name = input_data.parameters.get("strategy", "multi_query")
        
        try:
            strategy_class = self.strategy_registry.get_strategy("query_transform", strategy_name)
            strategy = strategy_class(config=input_data.parameters)
        except KeyError:
            return AgentResult(
                success=False,
                data=None,
                error=f"Query transform strategy '{strategy_name}' not found",
            )
        
        try:
            transformed_queries = await strategy.execute(input_data.data, context)
            
            return AgentResult(
                success=True,
                data=transformed_queries,
                metadata={"strategy": strategy_name, "num_queries": len(transformed_queries)},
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
            query: Original query
            strategy: Transformation strategy name
            context: Optional execution context
            
        Returns:
            List of transformed queries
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
