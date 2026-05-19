"""
BaseTool — the contract every QueryTransform tool must satisfy.

Design principles:
  - Single responsibility: one tool, one job.
  - Stateless: all state lives in QueryTransformState.
  - Async-first: execute() is always a coroutine.
  - Observable: every tool returns a ToolResult with latency + token usage.
  - Configurable: behaviour driven by ToolConfig, not hard-coded logic.
  - Independently testable: no hidden dependencies.
"""

from __future__ import annotations

import time
from abc import ABC, abstractmethod
from typing import ClassVar

import structlog

from packages.retrieval.query_transform.schemas import (
    QueryTransformState,
    ToolConfig,
    ToolResult,
)

logger = structlog.get_logger(__name__)


class BaseTool(ABC):
    """
    Abstract base class for all QueryTransform tools.

    Subclasses must implement:
        name        — unique registry key (class variable)
        description — human-readable purpose (class variable)
        execute()   — async method that mutates state and returns ToolResult

    The ``run()`` method wraps ``execute()`` with timing, error handling,
    and structured logging so subclasses stay focused on logic.
    """

    # Every concrete tool must declare these at class level.
    name: ClassVar[str]
    description: ClassVar[str]

    def __init_subclass__(cls, **kwargs: object) -> None:
        """Enforce that subclasses declare name and description."""
        super().__init_subclass__(**kwargs)
        if ABC not in cls.__bases__:  # skip intermediate ABCs
            for attr in ("name", "description"):
                if not hasattr(cls, attr):
                    raise TypeError(
                        f"{cls.__name__} must define class variable '{attr}'"
                    )

    @abstractmethod
    async def execute(
        self,
        state: QueryTransformState,
        config: ToolConfig,
    ) -> ToolResult:
        """
        Execute the tool.

        Implementations MUST:
          1. Mutate ``state`` in-place with their outputs.
          2. Call ``state.record_transformation(...)`` for every change.
          3. Return a ``ToolResult`` (success or failure).

        Implementations MUST NOT:
          - Retrieve documents.
          - Call other tools directly (use the planner for sequencing).
          - Raise exceptions — catch and return ToolResult(success=False).

        Args:
            state:  Shared mutable execution state.
            config: Tool-specific configuration.

        Returns:
            ToolResult describing the outcome.
        """
        raise NotImplementedError

    async def run(
        self,
        state: QueryTransformState,
        config: ToolConfig,
    ) -> ToolResult:
        """
        Public entry point — wraps execute() with cross-cutting concerns.

        Handles:
          - Wall-clock timing
          - Structured logging (start / success / failure)
          - Exception → ToolResult conversion (graceful degradation)

        Args:
            state:  Shared mutable execution state.
            config: Tool-specific configuration.

        Returns:
            ToolResult (never raises).
        """
        log = logger.bind(tool=self.name, request_id=str(state.request_id))
        log.info("tool_started")
        t0 = time.perf_counter()

        try:
            result = await self.execute(state, config)
            result.latency_ms = (time.perf_counter() - t0) * 1000
            if result.success:
                log.info(
                    "tool_succeeded",
                    latency_ms=round(result.latency_ms, 2),
                    tokens_used=result.tokens_used,
                )
            else:
                log.warning(
                    "tool_failed_gracefully",
                    error=result.error,
                    latency_ms=round(result.latency_ms, 2),
                )
            return result

        except Exception as exc:  # noqa: BLE001
            latency_ms = (time.perf_counter() - t0) * 1000
            log.error("tool_raised_exception", error=str(exc), exc_info=True)
            return ToolResult(
                tool_name=self.name,
                success=False,
                error=str(exc),
                latency_ms=latency_ms,
            )

    def __repr__(self) -> str:
        return f"{self.__class__.__name__}(name={self.name!r})"
