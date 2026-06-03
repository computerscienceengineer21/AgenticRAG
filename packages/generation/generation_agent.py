"""Generation agent for response generation — instrumented with Phoenix tracing."""

import structlog
from typing import Any, Optional

from packages.core.agents.base import BaseAgent
from packages.core.agents.capability import AgentCapability
from packages.core.context import ExecutionContext
from packages.core.metrics import MetricsCollector
from packages.core.registry import StrategyRegistry, ToolRegistry
from packages.observability.attributes import SpanAttributes
from packages.observability.decorators import trace_agent, trace_generation
from packages.shared.types import AgentInput, AgentResult, GenerationResult

logger = structlog.get_logger(__name__)


class GenerationAgent(BaseAgent):
    """
    Agent responsible for generating responses.
    
    Supports multiple generation strategies:
    - Standard (basic RAG generation)
    - Structured (JSON/schema-based generation)
    - Citation (generation with citations)
    """

    def __init__(
        self,
        strategy_registry: StrategyRegistry,
        tool_registry: ToolRegistry,
        metrics_collector: Optional[MetricsCollector] = None,
    ) -> None:
        """Initialize generation agent."""
        capabilities = [
            AgentCapability(
                name="response_generation",
                supported_tasks=["standard_gen", "structured_gen", "citation_gen"],
            )
        ]
        
        super().__init__(
            name="GenerationAgent",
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
        """Execute generation."""
        self.logger.info("generation_started")
        
        strategy_name = input_data.parameters.get("strategy", "standard")
        
        try:
            strategy_class = self.strategy_registry.get_strategy("generation", strategy_name)
            strategy = strategy_class(config=input_data.parameters)
        except KeyError:
            return AgentResult(
                success=False,
                data=None,
                error=f"Generation strategy '{strategy_name}' not found",
            )
        
        try:
            generation_result = await strategy.execute(input_data.data, context)
            
            return AgentResult(
                success=True,
                data=generation_result,
                metadata={"strategy": strategy_name},
            )
        except Exception as e:
            self.logger.error("generation_failed", error=str(e))
            return AgentResult(success=False, data=None, error=str(e))

    @trace_generation(strategy="standard")
    async def generate(
        self,
        query: str,
        context_chunks: list[Any],
        strategy: str = "standard",
        execution_context: Optional[ExecutionContext] = None,
    ) -> GenerationResult:
        """
        Generate response.
        
        Args:
            query: User query
            context_chunks: Retrieved context chunks
            strategy: Generation strategy name
            execution_context: Optional execution context
            
        Returns:
            GenerationResult with generated text
        """
        execution_context = execution_context or ExecutionContext()
        
        # Extract strategy configuration for prompt tracking
        try:
            from opentelemetry import trace as otel_trace
            import json
            
            current_span = otel_trace.get_current_span()
            if current_span and current_span.is_recording():
                current_span.set_attribute(
                    SpanAttributes.LLM_PROMPT_TEMPLATE_KEY,
                    f"generation_{strategy}",
                )
                current_span.set_attribute(
                    SpanAttributes.LLM_PROMPT_TEMPLATE_VERSION,
                    "1.0",
                )
        except Exception:
            pass
        
        input_data = AgentInput(
            data={"query": query, "context": context_chunks},
            parameters={"strategy": strategy},
        )
        
        result = await self.execute(input_data, execution_context)
        
        if not result.success:
            raise RuntimeError(f"Generation failed: {result.error}")
        
        return result.data
