"""
PhoenixTraceManager — OTel-backed implementation of the platform TraceManager.

Replaces InMemoryTraceManager in production.
Sends all spans to Arize Phoenix via OTLP.

This class bridges the platform's abstract TraceManager interface
(packages/orchestration/trace_manager.py) with the OTel SDK.

Design:
  - Wraps OTel spans in the platform's Span dataclass for interface compat.
  - Stores OTel span references in Span.attributes["_otel_span"] for
    later attribute updates.
  - Graceful degradation: all methods catch exceptions silently.
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Dict, Optional
from uuid import UUID

import structlog
from opentelemetry import trace as otel_trace
from opentelemetry.trace import SpanKind, StatusCode

from packages.observability.attributes import SpanAttributes
from packages.observability.manager import ObservabilityManager
from packages.orchestration.trace_manager import Span, TraceManager

logger = structlog.get_logger(__name__)

# Key used to store the live OTel span inside Span.attributes
_OTEL_SPAN_KEY = "_otel_span"
_OTEL_CTX_KEY = "_otel_ctx"


class PhoenixTraceManager(TraceManager):
    """
    Production TraceManager backed by OTel + Arize Phoenix.

    Implements the platform's TraceManager ABC and routes all spans
    through the ObservabilityManager to Phoenix.

    Usage (via DI container — not called directly)::

        trace_manager = PhoenixTraceManager(observability_manager)
        span = await trace_manager.start_trace("query_pipeline")
        # ... do work ...
        await trace_manager.end_span(span)
    """

    def __init__(self, obs_manager: ObservabilityManager) -> None:
        """
        Args:
            obs_manager: The platform ObservabilityManager.
        """
        self._obs = obs_manager
        self.logger = logger.bind(component="phoenix_trace_manager")

    async def start_trace(
        self,
        name: str,
        attributes: Optional[Dict[str, Any]] = None,
    ) -> Span:
        """
        Start a new root trace (SERVER span).

        Args:
            name:       Trace / span name.
            attributes: Initial span attributes.

        Returns:
            Platform Span wrapping the OTel span.
        """
        return await self._start_span_internal(
            name=name,
            parent_span=None,
            attributes=attributes,
            kind=SpanKind.SERVER,
        )

    async def start_span(
        self,
        name: str,
        parent_span: Optional[Span] = None,
        attributes: Optional[Dict[str, Any]] = None,
    ) -> Span:
        """
        Start a child span.

        Args:
            name:        Span name.
            parent_span: Optional parent platform Span.
            attributes:  Initial span attributes.

        Returns:
            Platform Span wrapping the OTel span.
        """
        return await self._start_span_internal(
            name=name,
            parent_span=parent_span,
            attributes=attributes,
            kind=SpanKind.INTERNAL,
        )

    async def end_span(
        self,
        span: Span,
        status: str = "ok",
    ) -> None:
        """
        End a span and flush it to Phoenix.

        Args:
            span:   Platform Span to end.
            status: "ok" or "error".
        """
        try:
            otel_span = span.attributes.get(_OTEL_SPAN_KEY)
            if otel_span is None:
                return

            span.end(status=status)

            if status == "error":
                otel_span.set_status(StatusCode.ERROR)
            else:
                otel_span.set_status(StatusCode.OK)

            # Copy any attributes added after span creation
            for k, v in span.attributes.items():
                if k.startswith("_"):
                    continue
                try:
                    if not isinstance(v, (str, bool, int, float)):
                        v = str(v)
                    otel_span.set_attribute(k, v)
                except Exception:
                    pass

            otel_span.end()

            # Detach context token
            ctx_token = span.attributes.get(_OTEL_CTX_KEY)
            if ctx_token is not None:
                from opentelemetry import context
                context.detach(ctx_token)

        except Exception as exc:
            self.logger.debug("end_span_failed", error=str(exc))

    async def trace_execution(
        self,
        execution_id: UUID,
        metadata: Dict[str, Any],
    ) -> None:
        """
        Record execution metadata as a span event on the current span.

        Args:
            execution_id: Execution identifier.
            metadata:     Execution metadata.
        """
        try:
            current_span = otel_trace.get_current_span()
            if current_span and current_span.is_recording():
                current_span.set_attribute(
                    SpanAttributes.EXECUTION_ID, str(execution_id)
                )
                for k, v in metadata.items():
                    try:
                        if not isinstance(v, (str, bool, int, float)):
                            v = str(v)
                        current_span.set_attribute(f"rag.execution.{k}", v)
                    except Exception:
                        pass
        except Exception as exc:
            self.logger.debug("trace_execution_failed", error=str(exc))

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    async def _start_span_internal(
        self,
        name: str,
        parent_span: Optional[Span],
        attributes: Optional[Dict[str, Any]],
        kind: SpanKind,
    ) -> Span:
        """Create an OTel span and wrap it in a platform Span."""
        try:
            tracer = self._obs.get_tracer("rag.trace_manager")

            # Build context from parent if provided
            ctx = None
            if parent_span is not None:
                parent_otel = parent_span.attributes.get(_OTEL_SPAN_KEY)
                if parent_otel is not None:
                    ctx = otel_trace.set_span_in_context(parent_otel)

            # Start OTel span (non-context-manager style for async compat)
            otel_span = tracer.start_span(
                name=name,
                kind=kind,
                context=ctx,
            )

            # Attach to current context
            from opentelemetry import context as otel_context
            token = otel_context.attach(
                otel_trace.set_span_in_context(otel_span)
            )

            # Set initial attributes
            if attributes:
                for k, v in attributes.items():
                    try:
                        if not isinstance(v, (str, bool, int, float)):
                            v = str(v)
                        otel_span.set_attribute(k, v)
                    except Exception:
                        pass

            # Build platform Span
            span_ctx = otel_span.get_span_context()
            trace_id = (
                format(span_ctx.trace_id, "032x")
                if span_ctx and span_ctx.is_valid
                else str(UUID(int=0))
            )

            platform_span = Span(
                name=name,
                trace_id=UUID(int=int(trace_id, 16)) if trace_id else UUID(int=0),
                attributes={
                    **(attributes or {}),
                    _OTEL_SPAN_KEY: otel_span,
                    _OTEL_CTX_KEY: token,
                },
            )

            return platform_span

        except Exception as exc:
            self.logger.error("start_span_failed", name=name, error=str(exc))
            # Return a no-op platform span
            return Span(name=name, attributes=attributes or {})
