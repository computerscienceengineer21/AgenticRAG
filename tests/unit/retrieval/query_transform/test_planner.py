"""
Unit tests for QueryTransformPlanner.

Tests dependency resolution, graceful degradation, and execution ordering.
"""

from __future__ import annotations

import json
from uuid import uuid4

import pytest

from packages.retrieval.query_transform.planner import QueryTransformPlanner
from packages.retrieval.query_transform.schemas import (
    QueryTransformConfig,
    QueryTransformState,
    ToolConfig,
    ToolExecutionConfig,
    ToolResult,
)
from packages.retrieval.query_transform.tool_registry import QueryTransformToolRegistry
from packages.retrieval.query_transform.tools.base import BaseTool


# ---------------------------------------------------------------------------
# Controllable test tools
# ---------------------------------------------------------------------------


class _SucceedingTool(BaseTool):
    name = "succeeding_tool"
    description = "Always succeeds."
    execution_order: list[str] = []  # class-level to track call order

    async def execute(self, state: QueryTransformState, config: ToolConfig) -> ToolResult:
        _SucceedingTool.execution_order.append(self.name)
        return ToolResult(tool_name=self.name, success=True)


class _FailingTool(BaseTool):
    name = "failing_tool"
    description = "Always fails."

    async def execute(self, state: QueryTransformState, config: ToolConfig) -> ToolResult:
        return ToolResult(tool_name=self.name, success=False, error="intentional failure")


class _OrderedTool(BaseTool):
    """Records its name into state.intermediate_outputs to verify ordering."""

    def __init__(self, tool_name: str) -> None:
        self._name = tool_name

    @property  # type: ignore[override]
    def name(self) -> str:  # type: ignore[override]
        return self._name

    description = "Records execution order."

    async def execute(self, state: QueryTransformState, config: ToolConfig) -> ToolResult:
        order = state.intermediate_outputs.setdefault("order", [])
        order.append(self._name)
        return ToolResult(tool_name=self._name, success=True)


def _make_state() -> QueryTransformState:
    return QueryTransformState(
        original_query="test query",
        working_query="test query",
        request_id=uuid4(),
    )


def _make_registry(*tools: BaseTool) -> QueryTransformToolRegistry:
    registry = QueryTransformToolRegistry()
    for t in tools:
        registry.register(t)
    return registry


def _make_config(tools: list[ToolExecutionConfig]) -> QueryTransformConfig:
    """Create a minimal config with the given tools."""
    return QueryTransformConfig(
        tools=tools,
        llm=LLMProviderConfig(provider="mock", model="mock-model"),
    )


from packages.retrieval.query_transform.schemas import LLMProviderConfig


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


class TestQueryTransformPlanner:
    @pytest.mark.asyncio
    async def test_executes_single_tool(self) -> None:
        registry = _make_registry(_SucceedingTool())
        config = _make_config([ToolExecutionConfig(name="succeeding_tool", order=1)])
        planner = QueryTransformPlanner(registry, config)
        state = _make_state()

        results = await planner.execute(state)

        assert len(results) == 1
        assert results[0].success is True
        assert results[0].tool_name == "succeeding_tool"

    @pytest.mark.asyncio
    async def test_executes_tools_in_order(self) -> None:
        t1 = _OrderedTool("tool_first")
        t2 = _OrderedTool("tool_second")
        t3 = _OrderedTool("tool_third")

        registry = _make_registry(t1, t2, t3)
        config = _make_config(
            tools=[
                ToolExecutionConfig(name="tool_third", order=30),
                ToolExecutionConfig(name="tool_first", order=10),
                ToolExecutionConfig(name="tool_second", order=20),
            ]
        )
        planner = QueryTransformPlanner(registry, config)
        state = _make_state()

        await planner.execute(state)

        order = state.intermediate_outputs["order"]
        assert order == ["tool_first", "tool_second", "tool_third"]

    @pytest.mark.asyncio
    async def test_failing_tool_does_not_abort_pipeline(self) -> None:
        registry = _make_registry(_FailingTool(), _SucceedingTool())
        config = _make_config(
            tools=[
                ToolExecutionConfig(name="failing_tool", order=10),
                ToolExecutionConfig(name="succeeding_tool", order=20),
            ]
        )
        planner = QueryTransformPlanner(registry, config)
        state = _make_state()

        results = await planner.execute(state)

        assert len(results) == 2
        assert results[0].success is False
        assert results[1].success is True  # pipeline continued

    @pytest.mark.asyncio
    async def test_dependent_tool_skipped_when_dependency_fails(self) -> None:
        registry = _make_registry(_FailingTool(), _SucceedingTool())
        config = _make_config(
            tools=[
                ToolExecutionConfig(name="failing_tool", order=10),
                ToolExecutionConfig(
                    name="succeeding_tool",
                    order=20,
                    depends_on=["failing_tool"],  # depends on the failing tool
                ),
            ]
        )
        planner = QueryTransformPlanner(registry, config)
        state = _make_state()

        results = await planner.execute(state)

        assert len(results) == 2
        assert results[0].success is False
        assert results[1].success is False  # skipped due to dependency
        assert "Skipped" in (results[1].error or "")

    @pytest.mark.asyncio
    async def test_disabled_tool_not_executed(self) -> None:
        registry = _make_registry(_SucceedingTool())
        config = _make_config([ToolExecutionConfig(name="succeeding_tool", enabled=False, order=1)])
        planner = QueryTransformPlanner(registry, config)
        state = _make_state()

        results = await planner.execute(state)
        assert results == []

    @pytest.mark.asyncio
    async def test_empty_pipeline_returns_empty_results(self) -> None:
        registry = QueryTransformToolRegistry()
        config = _make_config([])
        planner = QueryTransformPlanner(registry, config)
        state = _make_state()

        results = await planner.execute(state)
        assert results == []

    @pytest.mark.asyncio
    async def test_missing_tool_in_registry_skipped(self) -> None:
        registry = QueryTransformToolRegistry()  # empty
        config = _make_config([ToolExecutionConfig(name="nonexistent_tool", order=1)])
        planner = QueryTransformPlanner(registry, config)
        state = _make_state()

        results = await planner.execute(state)
        assert results == []  # skipped, not failed

    @pytest.mark.asyncio
    async def test_multiple_dependencies_all_must_succeed(self) -> None:
        t_a = _OrderedTool("tool_a")
        t_b = _FailingTool()
        t_c = _OrderedTool("tool_c")

        registry = _make_registry(t_a, t_b, t_c)
        config = _make_config(
            tools=[
                ToolExecutionConfig(name="tool_a", order=10),
                ToolExecutionConfig(name="failing_tool", order=20),
                ToolExecutionConfig(
                    name="tool_c",
                    order=30,
                    depends_on=["tool_a", "failing_tool"],
                ),
            ]
        )
        planner = QueryTransformPlanner(registry, config)
        state = _make_state()

        results = await planner.execute(state)

        assert results[0].success is True   # tool_a
        assert results[1].success is False  # failing_tool
        assert results[2].success is False  # tool_c skipped
