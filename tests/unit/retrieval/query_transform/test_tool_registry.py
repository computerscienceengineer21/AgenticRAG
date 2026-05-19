"""
Unit tests for QueryTransformToolRegistry.
"""

from __future__ import annotations

import pytest

from packages.retrieval.query_transform.schemas import ToolConfig, ToolExecutionConfig
from packages.retrieval.query_transform.tool_registry import QueryTransformToolRegistry
from packages.retrieval.query_transform.tools.base import BaseTool
from packages.retrieval.query_transform.schemas import QueryTransformState, ToolResult


# ---------------------------------------------------------------------------
# Minimal concrete tool for testing
# ---------------------------------------------------------------------------


class _DummyTool(BaseTool):
    name = "dummy_tool"
    description = "A dummy tool for testing."

    async def execute(self, state: QueryTransformState, config: ToolConfig) -> ToolResult:
        return ToolResult(tool_name=self.name, success=True)


class _AnotherTool(BaseTool):
    name = "another_tool"
    description = "Another dummy tool."

    async def execute(self, state: QueryTransformState, config: ToolConfig) -> ToolResult:
        return ToolResult(tool_name=self.name, success=True)


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


class TestQueryTransformToolRegistry:
    def test_register_and_get(self) -> None:
        registry = QueryTransformToolRegistry()
        tool = _DummyTool()
        registry.register(tool)
        assert registry.get("dummy_tool") is tool

    def test_duplicate_registration_raises(self) -> None:
        registry = QueryTransformToolRegistry()
        registry.register(_DummyTool())
        with pytest.raises(ValueError, match="already registered"):
            registry.register(_DummyTool())

    def test_override_allowed(self) -> None:
        registry = QueryTransformToolRegistry()
        t1 = _DummyTool()
        t2 = _DummyTool()
        registry.register(t1)
        registry.register(t2, override=True)
        assert registry.get("dummy_tool") is t2

    def test_get_missing_raises(self) -> None:
        registry = QueryTransformToolRegistry()
        with pytest.raises(KeyError, match="not found"):
            registry.get("nonexistent")

    def test_get_optional_returns_none(self) -> None:
        registry = QueryTransformToolRegistry()
        assert registry.get_optional("nonexistent") is None

    def test_contains(self) -> None:
        registry = QueryTransformToolRegistry()
        registry.register(_DummyTool())
        assert registry.contains("dummy_tool") is True
        assert registry.contains("missing") is False

    def test_unregister(self) -> None:
        registry = QueryTransformToolRegistry()
        registry.register(_DummyTool())
        registry.unregister("dummy_tool")
        assert not registry.contains("dummy_tool")

    def test_unregister_missing_raises(self) -> None:
        registry = QueryTransformToolRegistry()
        with pytest.raises(KeyError):
            registry.unregister("nonexistent")

    def test_register_many(self) -> None:
        registry = QueryTransformToolRegistry()
        registry.register_many([_DummyTool(), _AnotherTool()])
        assert len(registry) == 2

    def test_list_tools(self) -> None:
        registry = QueryTransformToolRegistry()
        registry.register_many([_DummyTool(), _AnotherTool()])
        names = registry.list_tools()
        assert "dummy_tool" in names
        assert "another_tool" in names

    def test_resolve_ordered_respects_order(self) -> None:
        registry = QueryTransformToolRegistry()
        registry.register_many([_DummyTool(), _AnotherTool()])

        configs = [
            ToolExecutionConfig(name="another_tool", order=5),
            ToolExecutionConfig(name="dummy_tool", order=1),
        ]
        resolved = registry.resolve_ordered(configs)
        assert resolved[0][0].name == "dummy_tool"
        assert resolved[1][0].name == "another_tool"

    def test_resolve_ordered_skips_disabled(self) -> None:
        registry = QueryTransformToolRegistry()
        registry.register(_DummyTool())

        configs = [ToolExecutionConfig(name="dummy_tool", enabled=False, order=1)]
        resolved = registry.resolve_ordered(configs)
        assert resolved == []

    def test_resolve_ordered_skips_missing(self) -> None:
        registry = QueryTransformToolRegistry()
        configs = [ToolExecutionConfig(name="not_registered", order=1)]
        resolved = registry.resolve_ordered(configs)
        assert resolved == []

    def test_len(self) -> None:
        registry = QueryTransformToolRegistry()
        assert len(registry) == 0
        registry.register(_DummyTool())
        assert len(registry) == 1
