"""
QueryTransformPlanner — orchestrates tool execution.

Responsibilities:
  - Resolve the ordered tool list from config.
  - Enforce dependency ordering (a tool only runs after its depends_on succeed).
  - Execute each tool via BaseTool.run() (never call execute() directly).
  - Collect ToolResults for observability.
  - Apply graceful degradation: a failed tool is logged but does not abort
    the pipeline unless it is a hard dependency of a later tool.

Design:
  - No business logic here — the planner is purely an execution engine.
  - Strategy selection, query rewriting, etc. live in tools.
  - The planner is independently testable with mock tools.
"""

from __future__ import annotations

import asyncio
from typing import Dict, List

import structlog

from packages.retrieval.query_transform.schemas import (
    QueryTransformConfig,
    QueryTransformState,
    ToolResult,
)
from packages.retrieval.query_transform.tool_registry import QueryTransformToolRegistry

logger = structlog.get_logger(__name__)


class QueryTransformPlanner:
    """
    Executes the tool pipeline defined in ``QueryTransformConfig.tools``.

    Execution model:
      - Tools are executed sequentially in ``order`` ascending.
      - If a tool's ``depends_on`` list contains a tool that failed,
        the dependent tool is skipped (not failed — it simply doesn't run).
      - All results are collected and returned for observability.

    Future extension points:
      - Parallel execution of independent tools (no shared depends_on).
      - Dynamic tool injection based on intermediate state signals.
      - Timeout enforcement per tool.
    """

    def __init__(
        self,
        tool_registry: QueryTransformToolRegistry,
        config: QueryTransformConfig,
    ) -> None:
        """
        Args:
            tool_registry: Registry of instantiated tools.
            config:        Agent-level configuration driving tool selection.
        """
        self._registry = tool_registry
        self._config = config
        self.logger = logger.bind(component="qt_planner")

    async def execute(self, state: QueryTransformState) -> List[ToolResult]:
        """
        Run the full tool pipeline against the given state.

        Args:
            state: Shared mutable execution state (mutated in-place).

        Returns:
            List of ToolResult objects in execution order.
        """
        ordered = self._registry.resolve_ordered(self._config.tools)
        results: List[ToolResult] = []
        succeeded: Dict[str, bool] = {}  # tool_name -> success

        self.logger.info(
            "pipeline_started",
            request_id=str(state.request_id),
            num_tools=len(ordered),
            tool_names=[tc.name for _, tc in ordered],
        )

        for tool, tool_exec_cfg in ordered:
            # ---- Dependency check ----------------------------------------
            blocked_by = self._check_dependencies(tool_exec_cfg.depends_on, succeeded)
            if blocked_by:
                self.logger.warning(
                    "tool_skipped_dependency_failed",
                    tool_name=tool.name,
                    blocked_by=blocked_by,
                )
                results.append(
                    ToolResult(
                        tool_name=tool.name,
                        success=False,
                        error=f"Skipped: dependency '{blocked_by}' failed.",
                    )
                )
                succeeded[tool.name] = False
                continue

            # ---- Execute ----------------------------------------------------
            result = await tool.run(state, tool_exec_cfg.config)
            results.append(result)
            succeeded[tool.name] = result.success

            # ---- Token tracking --------------------------------------------
            if self._config.enable_token_tracking and result.tokens_used:
                self.logger.debug(
                    "tokens_used",
                    tool_name=tool.name,
                    tokens=result.tokens_used,
                )

        self.logger.info(
            "pipeline_completed",
            request_id=str(state.request_id),
            num_succeeded=sum(1 for v in succeeded.values() if v),
            num_failed=sum(1 for v in succeeded.values() if not v),
        )

        return results

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _check_dependencies(
        depends_on: List[str],
        succeeded: Dict[str, bool],
    ) -> str | None:
        """
        Return the name of the first failed dependency, or None if all passed.

        A dependency is considered failed if it ran and returned success=False,
        OR if it was skipped (not present in succeeded at all).
        """
        for dep in depends_on:
            if not succeeded.get(dep, False):
                return dep
        return None
