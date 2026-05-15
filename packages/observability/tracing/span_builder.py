"""
SpanBuilder — fluent API for constructing richly-attributed spans.

Every span in the platform is built through SpanBuilder.  This ensures:
  - Consistent attribute naming (uses SpanAttributes constants)
  - Privacy redaction applied before writing attributes
  - JSON serialisation of complex values (lists, dicts)
  - Graceful error handling — attribute write failures never crash spans

Usage::

    with SpanBuilder(tracer, "agent.query_transform") as sb:
        sb.set(SpanAttributes.AGENT_NAME, "QueryTransformAgent")
        sb.set(SpanAttributes.RAG_QUERY_TEXT, query)
        sb.set_json(SpanAttributes.RAG_QUERY_ENTITIES, entities)
        # ... do work ...
        sb.set(SpanAttributes.AGENT_SUCCESS, True)
"""

from __future__ import annotations

import json
from contextlib import contextmanager
from typing import Any, Generator, Optional

import structlog
from opentelemetry import trace
from opentelemetry.trace import Span, SpanKind, StatusCode

from packages.observability.privacy import Redactor

logger = structlog.get_logger(__name__)


class SpanBuilder:
    """
    Fluent span builder with privacy redaction and JSON serialisation.

    Wraps an OTel Span and provides safe attribute-setting methods.
    """

    def __init__(
        self,
        span: Span,
        redactor: Optional[Redactor] = None,
    ) -> None:
        """
        Args:
            span:     The underlying OTel span.
            redactor: Optional privacy redactor.
        """
        self._span = span
        self._redactor = redactor

    @property
    def span(self) -> Span:
        """The underlying OTel span."""
        return self._span

    def set(self, key: str, value: Any) -> "SpanBuilder":
        """
        Set a span attribute with optional redaction.

        Args:
            key:   Attribute key (use SpanAttributes constants).
            value: Attribute value.

        Returns:
            self (fluent)
        """
        try:
            safe_value = (
                self._redactor.redact(key, value)
                if self._redactor
                else value
            )
            if safe_value is None:
                return self  # DROP policy
            # OTel only accepts str, bool, int, float, or sequences thereof
            if not isinstance(safe_value, (str, bool, int, float)):
                safe_value = str(safe_value)
            self._span.set_attribute(key, safe_value)
        except Exception as exc:
            logger.debug("span_attribute_write_failed", key=key, error=str(exc))
        return self

    def set_json(self, key: str, value: Any) -> "SpanBuilder":
        """
        Serialise value to JSON and set as a string attribute.

        Args:
            key:   Attribute key.
            value: Any JSON-serialisable value.

        Returns:
            self (fluent)
        """
        try:
            json_str = json.dumps(value, default=str)
            return self.set(key, json_str)
        except Exception as exc:
            logger.debug("span_json_serialise_failed", key=key, error=str(exc))
        return self

    def set_error(self, exc: Exception) -> "SpanBuilder":
        """
        Record an exception on the span and set status to ERROR.

        Args:
            exc: The exception to record.

        Returns:
            self (fluent)
        """
        try:
            self._span.record_exception(exc)
            self._span.set_status(StatusCode.ERROR, str(exc))
        except Exception:
            pass
        return self

    def set_ok(self) -> "SpanBuilder":
        """Set span status to OK."""
        try:
            self._span.set_status(StatusCode.OK)
        except Exception:
            pass
        return self

    def add_event(self, name: str, attributes: Optional[dict[str, Any]] = None) -> "SpanBuilder":
        """
        Add a span event.

        Args:
            name:       Event name.
            attributes: Optional event attributes.

        Returns:
            self (fluent)
        """
        try:
            safe_attrs = {}
            if attributes:
                for k, v in attributes.items():
                    safe_v = self._redactor.redact(k, v) if self._redactor else v
                    if safe_v is not None:
                        safe_attrs[k] = str(safe_v) if not isinstance(safe_v, (str, bool, int, float)) else safe_v
            self._span.add_event(name, attributes=safe_attrs)
        except Exception as exc:
            logger.debug("span_event_write_failed", name=name, error=str(exc))
        return self

    def __enter__(self) -> "SpanBuilder":
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> bool:
        if exc_val is not None:
            self.set_error(exc_val)
        else:
            self.set_ok()
        return False  # do not suppress exceptions


@contextmanager
def start_span(
    tracer: trace.Tracer,
    name: str,
    kind: SpanKind = SpanKind.INTERNAL,
    redactor: Optional[Redactor] = None,
    attributes: Optional[dict[str, Any]] = None,
) -> Generator[SpanBuilder, None, None]:
    """
    Context manager that starts a span and yields a SpanBuilder.

    Automatically ends the span on exit, recording any exception.

    Args:
        tracer:     OTel tracer.
        name:       Span name.
        kind:       OTel SpanKind.
        redactor:   Optional privacy redactor.
        attributes: Initial attributes to set on the span.

    Yields:
        SpanBuilder wrapping the active span.
    """
    with tracer.start_as_current_span(name, kind=kind) as span:
        builder = SpanBuilder(span, redactor=redactor)
        if attributes:
            for k, v in attributes.items():
                builder.set(k, v)
        try:
            yield builder
            builder.set_ok()
        except Exception as exc:
            builder.set_error(exc)
            raise
