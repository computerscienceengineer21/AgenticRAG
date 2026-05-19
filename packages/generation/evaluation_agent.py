"""Evaluation agent for response evaluation."""

import structlog
from typing import Any, Optional

from packages.core.agents.base import BaseAgent
from packages.core.agents.capability import AgentCapability
from packages.core.context import ExecutionContext
from packages.core.metrics import MetricsCollector
from packages.core.registry import ToolRegistry, StrategyRegistry
from packages.observability.decorators import trace_agent, trace_evaluation
from packages.shared.types import AgentInput, AgentResult, EvaluationResult

logger = structlog.get_logger(__name__)


class EvaluationAgent(BaseAgent):
    """
    Agent responsible for evaluating responses.
    
    Supports multiple evaluation strategies:
    - RAGAS (RAG Assessment)
    - Hallucination Detection
    - Human Evaluation
    """

    def __init__(
        self,
        strategy_registry: StrategyRegistry,
        tool_registry: ToolRegistry,
        metrics_collector: Optional[MetricsCollector] = None,
    ) -> None:
        """Initialize evaluation agent."""
        capabilities = [
            AgentCapability(
                name="response_evaluation",
                supported_tasks=["ragas_eval", "hallucination_check", "human_eval"],
            )
        ]
        
        super().__init__(
            name="EvaluationAgent",
            capabilities=capabilities,
            tool_registry=tool_registry,
            metrics_collector=metrics_collector,
        )
        
        self.strategy_registry = strategy_registry

    @trace_agent()
    async def _execute_internal(
        self,
        input_data: AgentInput,
        context: ExecutionContext,
        tool: Optional[Any],
    ) -> AgentResult:
        """Execute evaluation."""
        self.logger.info("evaluation_started")
        
        strategy_name = input_data.parameters.get("strategy", "ragas")
        
        try:
            strategy_class = self.strategy_registry.get_strategy("evaluation", strategy_name)
            strategy = strategy_class(config=input_data.parameters)
        except KeyError:
            return AgentResult(
                success=False,
                data=None,
                error=f"Evaluation strategy '{strategy_name}' not found",
            )
        
        try:
            evaluation_result = await strategy.execute(input_data.data, context)
            
            return AgentResult(
                success=True,
                data=evaluation_result,
                metadata={"strategy": strategy_name},
            )
        except Exception as e:
            self.logger.error("evaluation_failed", error=str(e))
            return AgentResult(success=False, data=None, error=str(e))

    @trace_evaluation()
    async def evaluate(
        self,
        query: str,
        response: str,
        context: list[Any],
        strategy: str = "ragas",
        execution_context: Optional[ExecutionContext] = None,
    ) -> EvaluationResult:
        """
        Evaluate response quality.
        
        Args:
            query: Original query
            response: Generated response
            context: Retrieved context
            strategy: Evaluation strategy name
            execution_context: Optional execution context
            
        Returns:
            EvaluationResult with scores and metrics
        """
        execution_context = execution_context or ExecutionContext()
        
        input_data = AgentInput(
            data={"query": query, "response": response, "context": context},
            parameters={"strategy": strategy},
        )
        
        result = await self.execute(input_data, execution_context)
        
        if not result.success:
            raise RuntimeError(f"Evaluation failed: {result.error}")
        
        return result.data
