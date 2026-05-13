"""Base agent abstraction following the Strategy and Template Method patterns."""

import structlog
from abc import ABC, abstractmethod
from typing import Any, Dict, List, Optional, Protocol
from uuid import UUID, uuid4

from packages.core.agents.capability import AgentCapability
from packages.core.context import ExecutionContext
from packages.core.metrics import MetricsCollector
from packages.core.registry import ToolRegistry
from packages.shared.types import AgentResult, AgentInput

logger = structlog.get_logger(__name__)


class Tool(Protocol):
    """Protocol defining the interface for agent tools."""

    name: str
    description: str

    async def execute(self, **kwargs: Any) -> Any:
        """Execute the tool with given parameters."""
        ...


class BaseAgent(ABC):
    """
    Abstract base class for all agents in the system.
    
    Implements the Template Method pattern for agent execution flow.
    Agents are responsible for:
    - Input validation
    - Tool selection and execution
    - Metrics emission
    - Error handling
    
    Attributes:
        agent_id: Unique identifier for the agent instance
        name: Human-readable agent name
        capabilities: List of capabilities this agent supports
        tool_registry: Registry of available tools
        metrics_collector: Collector for agent metrics
    """

    def __init__(
        self,
        name: str,
        capabilities: List[AgentCapability],
        tool_registry: ToolRegistry,
        metrics_collector: Optional[MetricsCollector] = None,
    ) -> None:
        """
        Initialize the base agent.
        
        Args:
            name: Agent name
            capabilities: List of agent capabilities
            tool_registry: Registry of available tools
            metrics_collector: Optional metrics collector
        """
        self.agent_id: UUID = uuid4()
        self.name = name
        self.capabilities = capabilities
        self.tool_registry = tool_registry
        self.metrics_collector = metrics_collector
        self.logger = logger.bind(agent_id=str(self.agent_id), agent_name=name)

    async def execute(self, input_data: AgentInput, context: ExecutionContext) -> AgentResult:
        """
        Template method for agent execution.
        
        This method orchestrates the agent execution flow:
        1. Validate input
        2. Select appropriate tool
        3. Execute the agent logic
        4. Emit metrics
        5. Handle errors
        
        Args:
            input_data: Input data for the agent
            context: Execution context
            
        Returns:
            AgentResult containing execution results
            
        Raises:
            ValidationError: If input validation fails
            ExecutionError: If execution fails
        """
        self.logger.info("agent_execution_started", input_type=type(input_data).__name__)
        
        try:
            # Step 1: Validate input
            await self.validate_input(input_data, context)
            
            # Step 2: Select tool if needed
            tool = await self.select_tool(input_data, context)
            
            # Step 3: Execute agent-specific logic
            result = await self._execute_internal(input_data, context, tool)
            
            # Step 4: Emit metrics
            await self.emit_metrics(result, context)
            
            self.logger.info("agent_execution_completed", success=True)
            return result
            
        except Exception as e:
            self.logger.error("agent_execution_failed", error=str(e), exc_info=True)
            await self.emit_metrics(None, context, error=e)
            raise

    @abstractmethod
    async def _execute_internal(
        self,
        input_data: AgentInput,
        context: ExecutionContext,
        tool: Optional[Tool],
    ) -> AgentResult:
        """
        Internal execution logic to be implemented by concrete agents.
        
        Args:
            input_data: Validated input data
            context: Execution context
            tool: Selected tool (if any)
            
        Returns:
            AgentResult with execution results
        """
        raise NotImplementedError("Concrete agents must implement _execute_internal")

    async def validate_input(self, input_data: AgentInput, context: ExecutionContext) -> None:
        """
        Validate input data before execution.
        
        Args:
            input_data: Input to validate
            context: Execution context
            
        Raises:
            ValidationError: If validation fails
        """
        # TODO: Implement comprehensive input validation
        self.logger.debug("validating_input")
        
        if not input_data:
            raise ValueError("Input data cannot be empty")

    async def select_tool(
        self,
        input_data: AgentInput,
        context: ExecutionContext,
    ) -> Optional[Tool]:
        """
        Select appropriate tool for execution.
        
        Args:
            input_data: Input data
            context: Execution context
            
        Returns:
            Selected tool or None
        """
        # TODO: Implement intelligent tool selection logic
        self.logger.debug("selecting_tool")
        return None

    async def emit_metrics(
        self,
        result: Optional[AgentResult],
        context: ExecutionContext,
        error: Optional[Exception] = None,
    ) -> None:
        """
        Emit execution metrics.
        
        Args:
            result: Execution result (if successful)
            context: Execution context
            error: Exception (if failed)
        """
        if not self.metrics_collector:
            return
            
        # TODO: Emit comprehensive metrics
        self.logger.debug("emitting_metrics")
        
        metrics = {
            "agent_id": str(self.agent_id),
            "agent_name": self.name,
            "success": error is None,
            "execution_id": str(context.execution_id),
        }
        
        if error:
            metrics["error_type"] = type(error).__name__
            
        # await self.metrics_collector.record(metrics)

    def get_capabilities(self) -> List[AgentCapability]:
        """
        Get agent capabilities.
        
        Returns:
            List of agent capabilities
        """
        return self.capabilities

    def supports_task(self, task_type: str) -> bool:
        """
        Check if agent supports a specific task type.
        
        Args:
            task_type: Type of task to check
            
        Returns:
            True if agent supports the task
        """
        return any(task_type in cap.supported_tasks for cap in self.capabilities)

    def __repr__(self) -> str:
        """String representation of the agent."""
        return f"{self.__class__.__name__}(id={self.agent_id}, name={self.name})"
