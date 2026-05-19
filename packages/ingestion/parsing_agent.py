"""Parsing agent for document parsing."""

import structlog
from typing import Any, List, Optional

from packages.core.agents.base import BaseAgent
from packages.core.agents.capability import AgentCapability
from packages.core.context import ExecutionContext
from packages.core.metrics import MetricsCollector
from packages.core.registry import ToolRegistry, StrategyRegistry
from packages.observability.decorators import trace_agent, trace_ingestion
from packages.shared.types import AgentInput, AgentResult, Document

logger = structlog.get_logger(__name__)


class ParsingAgent(BaseAgent):
    """
    Agent responsible for parsing documents.
    
    Supports multiple parsing strategies:
    - PyPDF
    - Unstructured
    - OCR
    - Tika
    """

    def __init__(
        self,
        strategy_registry: StrategyRegistry,
        tool_registry: ToolRegistry,
        metrics_collector: Optional[MetricsCollector] = None,
    ) -> None:
        """
        Initialize parsing agent.
        
        Args:
            strategy_registry: Registry of parsing strategies
            tool_registry: Tool registry
            metrics_collector: Optional metrics collector
        """
        capabilities = [
            AgentCapability(
                name="document_parsing",
                supported_tasks=["parse_pdf", "parse_docx", "parse_html", "ocr"],
            )
        ]
        
        super().__init__(
            name="ParsingAgent",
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
        """Execute parsing."""
        self.logger.info("parsing_started")
        
        # Get strategy from parameters
        strategy_name = input_data.parameters.get("strategy", "pypdf")
        
        # Get strategy from registry
        try:
            strategy_class = self.strategy_registry.get_strategy("parsing", strategy_name)
            strategy = strategy_class(config=input_data.parameters)
        except KeyError:
            return AgentResult(
                success=False,
                data=None,
                error=f"Parsing strategy '{strategy_name}' not found",
            )
        
        # Execute strategy
        try:
            documents = await strategy.execute(input_data.data, context)
            
            return AgentResult(
                success=True,
                data=documents,
                metadata={"strategy": strategy_name, "num_documents": len(documents)},
            )
        except Exception as e:
            self.logger.error("parsing_failed", error=str(e))
            return AgentResult(success=False, data=None, error=str(e))

    @trace_ingestion()
    async def parse(
        self,
        documents: List[Any],
        strategy: str = "pypdf",
        context: Optional[ExecutionContext] = None,
    ) -> List[Document]:
        """
        Parse documents.
        
        Args:
            documents: Documents to parse
            strategy: Parsing strategy name
            context: Optional execution context
            
        Returns:
            List of parsed documents
        """
        context = context or ExecutionContext()
        
        input_data = AgentInput(
            data=documents,
            parameters={"strategy": strategy},
        )
        
        result = await self.execute(input_data, context)
        
        if not result.success:
            raise RuntimeError(f"Parsing failed: {result.error}")
        
        return result.data
