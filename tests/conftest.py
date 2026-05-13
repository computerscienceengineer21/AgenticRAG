"""Pytest configuration and fixtures."""

import pytest
from typing import AsyncGenerator

from packages.core.context import ExecutionContext
from packages.core.metrics import InMemoryMetricsCollector
from packages.core.registry import StrategyRegistry, ToolRegistry
from packages.orchestration.decision_engine import DecisionEngine
from packages.orchestration.feedback_manager import FeedbackManager
from packages.orchestration.runtime_state import InMemoryStateStore
from packages.orchestration.trace_manager import InMemoryTraceManager


@pytest.fixture
def execution_context() -> ExecutionContext:
    """Create execution context fixture."""
    return ExecutionContext()


@pytest.fixture
def tool_registry() -> ToolRegistry:
    """Create tool registry fixture."""
    return ToolRegistry()


@pytest.fixture
def strategy_registry() -> StrategyRegistry:
    """Create strategy registry fixture."""
    return StrategyRegistry()


@pytest.fixture
def metrics_collector() -> InMemoryMetricsCollector:
    """Create metrics collector fixture."""
    return InMemoryMetricsCollector()


@pytest.fixture
def trace_manager() -> InMemoryTraceManager:
    """Create trace manager fixture."""
    return InMemoryTraceManager()


@pytest.fixture
def state_store() -> InMemoryStateStore:
    """Create state store fixture."""
    return InMemoryStateStore()


@pytest.fixture
def decision_engine() -> DecisionEngine:
    """Create decision engine fixture."""
    return DecisionEngine()


@pytest.fixture
def feedback_manager() -> FeedbackManager:
    """Create feedback manager fixture."""
    return FeedbackManager()


@pytest.fixture(scope="function")
async def async_cleanup() -> AsyncGenerator[None, None]:
    """Async cleanup fixture."""
    yield
    # Cleanup code here
