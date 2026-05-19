"""Chunking agent for document chunking."""

import structlog
from typing import Any, List, Optional

from packages.core.agents.base import BaseAgent
from packages.core.agents.capability import AgentCapability
from packages.core.context import ExecutionContext
from packages.core.metrics import MetricsCollector
from packages.core.registry import ToolRegistry, StrategyRegistry
from packages.observability.decorators import trace_agent, trace_ingestion
from packages.shared.types import AgentInput, AgentResult, Chunk, Document

logger = structlog.get_logger(__name__)


class ChunkingAgent(BaseAgent):
    """
    Agent responsible for chunking documents.
    
    Supports multiple chunking strategies:
    - Fixed
    - Semantic
    - Hierarchical
    - Agentic
    """

    def __init__(
        self,
        strategy_registry: StrategyRegistry,
        tool_registry: ToolRegistry,
        metrics_collector: Optional[MetricsCollector] = None,
    ) -> None:
        """Initialize chunking agent."""
        capabilities = [
            AgentCapability(
                name="document_chunking",
                supported_tasks=["chunk_fixed", "chunk_semantic", "chunk_hierarchical"],
            )
        ]
        
        super().__init__(
            name="ChunkingAgent",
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
        """Execute chunking."""
        self.logger.info("chunking_started")
        
        strategy_name = input_data.parameters.get("strategy", "fixed")
        
        try:
            strategy_class = self.strategy_registry.get_strategy("chunking", strategy_name)
            strategy = strategy_class(config=input_data.parameters)
        except KeyError:
            return AgentResult(
                success=False,
                data=None,
                error=f"Chunking strategy '{strategy_name}' not found",
            )
        
        try:
            chunks = await strategy.execute(input_data.data, context)
            
            return AgentResult(
                success=True,
                data=chunks,
                metadata={"strategy": strategy_name, "num_chunks": len(chunks)},
            )
        except Exception as e:
            self.logger.error("chunking_failed", error=str(e))
            return AgentResult(success=False, data=None, error=str(e))

    @trace_ingestion()
    async def chunk(
        self,
        documents: List[Document],
        strategy: str = "fixed",
        chunk_size: int = 512,
        context: Optional[ExecutionContext] = None,
    ) -> List[Chunk]:
        """
        Chunk documents.
        
        Args:
            documents: Documents to chunk
            strategy: Chunking strategy name
            chunk_size: Size of chunks
            context: Optional execution context
            
        Returns:
            List of chunks
        """
        context = context or ExecutionContext()
        
        input_data = AgentInput(
            data=documents,
            parameters={"strategy": strategy, "chunk_size": chunk_size},
        )
        
        result = await self.execute(input_data, context)
        
        if not result.success:
            raise RuntimeError(f"Chunking failed: {result.error}")
        
        return result.data
