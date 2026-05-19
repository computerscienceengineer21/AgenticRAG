"""
Structured logging setup with OpenTelemetry trace correlation.

Configures structlog to output JSON in production and pretty-printed
logs in development, always including trace_id and span_id if a trace is active.
"""

from __future__ import annotations

import logging
import sys
from typing import Any, Dict

import structlog
from opentelemetry import trace

from packages.observability.config import ObservabilityConfig


def add_otel_trace_info(_, __, event_dict: Dict[str, Any]) -> Dict[str, Any]:
    """
    Processor that adds trace_id and span_id to the event_dict.
    """
    span = trace.get_current_span()
    if span.is_recording():
        ctx = span.get_span_context()
        if ctx.is_valid:
            event_dict["trace_id"] = format(ctx.trace_id, "032x")
            event_dict["span_id"] = format(ctx.span_id, "016x")
    return event_dict


def setup_logging(config: ObservabilityConfig) -> None:
    """
    Configure structlog for the platform.
    
    Args:
        config: Observability configuration.
    """
    processors = [
        structlog.contextvars.merge_contextvars,
        structlog.processors.add_log_level,
        structlog.processors.StackInfoRenderer(),
        structlog.dev.set_exc_info,
        structlog.processors.TimeStamper(fmt="iso"),
        add_otel_trace_info,
        structlog.processors.format_exc_info,
    ]

    if config.environment == "production":
        processors.append(structlog.processors.JSONRenderer())
    else:
        processors.append(structlog.dev.ConsoleRenderer())

    structlog.configure(
        processors=processors,
        logger_factory=structlog.PrintLoggerFactory(),
        cache_logger_on_first_use=True,
    )

    # Bridge standard logging to structlog
    logging.basicConfig(
        format="%(message)s",
        stream=sys.stdout,
        level=logging.INFO,
    )
