"""
Trace context propagation across async boundaries.

OTel context propagation works automatically within a single async task
via contextvars.  This module provides helpers for:
  - Extracting the current span context (for logging correlation)
  - Injecting context into background tasks / Celery workers
  - Restoring context in async callbacks

Design:
  - Uses OTel's built-in context API — no custom state.
  - TraceContext is a lightweight value object for passing context
    across service boundaries (e.g. HTTP headers, message queues).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Optional

from opentelemetry import context, trace
from opentelemetry.propagators.textmap import DefaultGetter, DefaultSetter
from opentelemetry.propagate import extract, inject


@dataclass(frozen=True)
class TraceContext:
    """
    Serialisable trace context for cross-boundary propagation.

    Attributes:
        trace_id:   Hex-encoded 128-bit trace ID (or empty string).
        span_id:    Hex-encoded 64-bit span ID (or empty string).
        headers:    W3C traceparent/tracestate headers for HTTP propagation.
    """

    trace_id: str
    span_id: str
    headers: Dict[str, str]

    @property
    def is_valid(self) -> bool:
        """True if this context contains a real trace."""
        return bool(self.trace_id and self.trace_id != "0" * 32)


def get_current_span_context() -> TraceContext:
    """
    Extract the current OTel span context from the active context.

    Returns:
        TraceContext with current trace/span IDs and propagation headers.
    """
    span = trace.get_current_span()
    span_ctx = span.get_span_context()

    if span_ctx and span_ctx.is_valid:
        trace_id = format(span_ctx.trace_id, "032x")
        span_id = format(span_ctx.span_id, "016x")
    else:
        trace_id = ""
        span_id = ""

    # Inject W3C traceparent headers for HTTP propagation
    headers: Dict[str, str] = {}
    inject(headers)

    return TraceContext(trace_id=trace_id, span_id=span_id, headers=headers)


def extract_context_from_headers(headers: Dict[str, str]) -> Any:
    """
    Extract OTel context from incoming HTTP headers.

    Use this in FastAPI middleware or Celery task consumers to restore
    the parent trace context.

    Args:
        headers: Dict of HTTP headers (e.g. {"traceparent": "..."}).

    Returns:
        OTel Context object (pass to context.attach()).
    """
    return extract(headers)


def attach_context(ctx: Any) -> Any:
    """
    Attach an OTel context to the current thread/task.

    Args:
        ctx: OTel Context object from extract_context_from_headers().

    Returns:
        Token that must be passed to detach_context() when done.
    """
    return context.attach(ctx)


def detach_context(token: Any) -> None:
    """
    Detach a previously attached context.

    Args:
        token: Token returned by attach_context().
    """
    context.detach(token)
