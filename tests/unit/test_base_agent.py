"""Unit tests for BaseAgent."""

import pytest
from unittest.mock import AsyncMock, MagicMock

from packages.core.agents.base import BaseAgent
from packages.core.agents.capability import AgentCapability
from packages.core.context import ExecutionContext
from packages.core.registry import ToolRegistry
from packages.shared.types import AgentInput, AgentResult


class ConcreteAgent(BaseAgent):
    """Concrete agent for testing."""

    async def _execute_internal(self, input_data, context, tool):
        """Test implementation."""
        return AgentResult(success=True, data="test_result")


@pytest.fixture
def tool_registry():
    """Create tool registry fixture."""
    return ToolRegistry()


@pytest.fixture
def agent(tool_registry):
    """Create agent fixture."""
    capabilities = [
        AgentCapability(name="test", supported_tasks=["test_task"])
    ]
    return ConcreteAgent(
        name="TestAgent",
        capabilities=capabilities,
        tool_registry=tool_registry,
    )


@pytest.mark.asyncio
async def test_agent_execute_success(agent):
    """Test successful agent execution."""
    input_data = AgentInput(data="test_input")
    context = ExecutionContext()
    
    result = await agent.execute(input_data, context)
    
    assert result.success is True
    assert result.data == "test_result"


@pytest.mark.asyncio
async def test_agent_supports_task(agent):
    """Test agent task support check."""
    assert agent.supports_task("test_task") is True
    assert agent.supports_task("unknown_task") is False


def test_agent_get_capabilities(agent):
    """Test getting agent capabilities."""
    capabilities = agent.get_capabilities()
    
    assert len(capabilities) == 1
    assert capabilities[0].name == "test"
