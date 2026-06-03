"""
QueryTransform-specific tool registry.

Extends the platform's generic Registry with:
  - Type-safe tool lookup (returns BaseTool, not Any)
  - Bulk registration helpers
  - Ordered tool listing (respects ToolExecutionConfig.order)
"""

from __future__ import annotations

from typing import List, Optional, Type

import structlog

from packages.core.registry import ToolRegistry
from packages.retrieval.query_transform.schemas import ToolExecutionConfig
from packages.retrieval.query_transform.tools.base import BaseTool

logger = structlog.get_logger(__name__)


class QueryTransformToolRegistry(ToolRegistry):
    """
    Registry for QueryTransform tools.

    Tools are registered by their ``BaseTool.name`` class variable.
    The registry is the single source of truth for which tools exist;
    the planner decides which ones to run and in what order.

    Usage::

        registry = QueryTransformToolRegistry()
        registry.register(AmbiguityDetectionTool(...))
        tool = registry.get("ambiguity_detection")
    """

    def __init__(self) -> None:
        super().__init__()
        self.logger = logger.bind(component="qt_tool_registry")

    # ------------------------------------------------------------------
    # Registration
    # ------------------------------------------------------------------

    def register(self, tool: BaseTool, override: bool = False) -> None:
        """
        Register a tool instance.

        Args:
            tool:     Instantiated tool (must have ``name`` class variable).
            override: If False, raises on duplicate name.

        Raises:
            ValueError: If name already registered and override is False.
        """
        if self.contains(tool.name) and not override:
            raise ValueError(
                f"Tool '{tool.name}' is already registered. "
                "Pass override=True to replace it."
            )
        self._items[tool.name] = tool
        self.logger.info("tool_registered", tool_name=tool.name)

    def register_many(self, tools: List[BaseTool], override: bool = False) -> None:
        """Register multiple tools at once."""
        for tool in tools:
            self.register(tool, override=override)

    def unregister(self, name: str) -> None:
        """Remove a tool from the registry."""
        if not self.contains(name):
            raise KeyError(f"Tool '{name}' not found in registry.")
        self._items.pop(name)
        self.logger.info("tool_unregistered", tool_name=name)

    # ------------------------------------------------------------------
    # Lookup
    # ------------------------------------------------------------------

    def get(self, name: str) -> BaseTool:
        """
        Get a tool by name.

        Raises:
            KeyError: If tool not found.
        """
        if not self.contains(name):
            available = self.list_tools()
            raise KeyError(
                f"Tool '{name}' not found. Available tools: {available}"
            )
        return super().get_tool(name)

    def get_optional(self, name: str) -> Optional[BaseTool]:
        """Get a tool by name, returning None if not found."""
        return super().get_optional(name)

    def contains(self, name: str) -> bool:
        """Check if a tool is registered."""
        return super().contains(name)

    # ------------------------------------------------------------------
    # Ordered resolution
    # ------------------------------------------------------------------

    def resolve_ordered(
        self,
        tool_configs: List[ToolExecutionConfig],
    ) -> List[tuple[BaseTool, ToolExecutionConfig]]:
        """
        Resolve an ordered list of (tool, config) pairs from execution configs.

        Only enabled tools that exist in the registry are included.
        Configs are sorted by ``ToolExecutionConfig.order`` ascending.

        Args:
            tool_configs: List of tool execution configs from QueryTransformConfig.

        Returns:
            Sorted list of (BaseTool instance, ToolExecutionConfig) pairs.
        """
        resolved: List[tuple[BaseTool, ToolExecutionConfig]] = []

        for tc in sorted(tool_configs, key=lambda c: c.order):
            if not tc.enabled:
                self.logger.debug("tool_skipped_disabled", tool_name=tc.name)
                continue
            tool = self.get_optional(tc.name)
            if tool is None:
                self.logger.warning("tool_not_found_in_registry", tool_name=tc.name)
                continue
            resolved.append((tool, tc))

        return resolved

    # ------------------------------------------------------------------
    # Introspection
    # ------------------------------------------------------------------

    def list_tools(self) -> List[str]:
        """Return all registered tool names."""
        return super().list_tools()

    def __len__(self) -> int:
        return len(self._items)

    def __repr__(self) -> str:
        return f"QueryTransformToolRegistry(tools={self.list_tools()})"
