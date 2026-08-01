"""Pytest configuration and fixtures."""

import os

import pytest
from typing import AsyncGenerator

from packages.core.context import ExecutionContext
from packages.core.metrics import InMemoryMetricsCollector
from packages.core.registry import StrategyRegistry, ToolRegistry
from packages.orchestration.decision_engine import DecisionEngine
from packages.orchestration.feedback_manager import FeedbackManager
from packages.orchestration.runtime_state import InMemoryStateStore
from packages.orchestration.trace_manager import InMemoryTraceManager
from packages.shared.config import get_settings


@pytest.fixture(scope="session", autouse=True)
def isolate_table_artifacts(tmp_path_factory):
    """Keep table artifacts written during tests out of the working tree.

    Chunking a table-bearing fixture writes a Parquet file per qualifying table. With
    the artifact threshold low enough for ordinary report tables, a full run otherwise
    leaves dozens of files in ``./data/tables`` and pollutes whatever the developer
    has ingested locally.
    """
    directory = tmp_path_factory.mktemp("table-artifacts")
    previous = os.environ.get("TABLE_ARTIFACT_DIR")
    os.environ["TABLE_ARTIFACT_DIR"] = str(directory)
    get_settings.cache_clear()
    try:
        yield directory
    finally:
        if previous is None:
            os.environ.pop("TABLE_ARTIFACT_DIR", None)
        else:
            os.environ["TABLE_ARTIFACT_DIR"] = previous
        get_settings.cache_clear()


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
