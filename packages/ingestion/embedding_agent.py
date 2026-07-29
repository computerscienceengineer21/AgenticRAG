"""Embedding agent for generating embeddings."""

from opentelemetry import trace
import structlog
from typing import Any, List, Optional

from packages.core.agents.base import BaseAgent
from packages.core.agents.capability import AgentCapability
from packages.core.context import ExecutionContext
from packages.core.metrics import MetricsCollector
from packages.core.registry import ToolRegistry, StrategyRegistry
from packages.observability.attributes import SpanAttributes
from packages.observability.decorators import trace_agent, trace_ingestion
from packages.shared.types import AgentInput, AgentResult, Chunk

logger = structlog.get_logger(__name__)


class EmbeddingAgent(BaseAgent):
    """
    Agent responsible for generating embeddings.
    
    Supports multiple embedding strategies:
    - OpenAI
    - BGE
    - Qwen
    - Nomic
    """

    def __init__(
        self,
        strategy_registry: StrategyRegistry,
        tool_registry: ToolRegistry,
        metrics_collector: Optional[MetricsCollector] = None,
    ) -> None:
        """Initialize embedding agent."""
        capabilities = [
            AgentCapability(
                name="embedding_generation",
                supported_tasks=["embed_text", "embed_batch"],
            )
        ]
        
        super().__init__(
            name="EmbeddingAgent",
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

    @trace_agent()
    async def _execute_internal(
        self,
        input_data: AgentInput,
        context: ExecutionContext,
        tool: Optional[Any],
    ) -> AgentResult:
        """Execute embedding."""
        self.logger.info("embedding_started")
        
        strategy_name = input_data.parameters.get("strategy", "bge_multilingual")
        self._set_span_attr(SpanAttributes.INGESTION_EXECUTOR, "EmbeddingAgent")
        self._set_span_attr(SpanAttributes.INGESTION_EXECUTED_STRATEGY, str(strategy_name))
        self._set_span_attr(SpanAttributes.INGESTION_EMBEDDING_STRATEGY, str(strategy_name))
        if isinstance(input_data.data, list):
            self._set_span_attr(SpanAttributes.INGESTION_CHUNK_COUNT, len(input_data.data))
        if input_data.metadata.get("step_id"):
            self._set_span_attr(SpanAttributes.PLAN_ID, str(input_data.metadata.get("plan_id", "")))
            self._set_span_attr(SpanAttributes.PLAN_STEP_NAME, str(input_data.metadata.get("step_id", "")))
            self._set_span_attr(SpanAttributes.PLAN_STEP_AGENT, str(input_data.metadata.get("step_agent", "")))
        
        try:
            strategy_class = self.strategy_registry.get_strategy("embedding", strategy_name)
            strategy = strategy_class(config=input_data.parameters)
        except KeyError:
            return AgentResult(
                success=False,
                data=None,
                error=f"Embedding strategy '{strategy_name}' not found",
            )
        
        try:
            chunks_with_embeddings = await strategy.execute(input_data.data, context)
            
            return AgentResult(
                success=True,
                data=chunks_with_embeddings,
                metadata={"strategy": strategy_name, "num_chunks": len(chunks_with_embeddings)},
            )
        except Exception as e:
            self.logger.error("embedding_failed", error=str(e))
            return AgentResult(success=False, data=None, error=str(e))

    @trace_ingestion()
    async def embed(
        self,
        chunks: List[Chunk],
        strategy: str = "bge_multilingual",
        context: Optional[ExecutionContext] = None,
    ) -> List[Chunk]:
        """
        Generate embeddings for chunks.
        
        Args:
            chunks: Chunks to embed
            strategy: Embedding strategy name
            context: Optional execution context
            
        Returns:
            Chunks with embeddings
        """
        context = context or ExecutionContext()
        
        input_data = AgentInput(
            data=chunks,
            parameters={"strategy": strategy},
        )
        
        result = await self.execute(input_data, context)
        
        if not result.success:
            raise RuntimeError(f"Embedding failed: {result.error}")
        
        return result.data
