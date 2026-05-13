"""Trace manager for distributed tracing."""

import structlog
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Dict, List, Optional
from uuid import UUID, uuid4

logger = structlog.get_logger(__name__)


@dataclass
class Span:
    """
    Trace span representing a unit of work.
    
    Attributes:
        span_id: Unique span identifier
        trace_id: Parent trace identifier
        name: Span name
        start_time: Start timestamp
        end_time: End timestamp
        attributes: Span attributes
        events: Span events
        status: Span status
    """

    span_id: UUID = field(default_factory=uuid4)
    trace_id: UUID = field(default_factory=uuid4)
    name: str = ""
    start_time: datetime = field(default_factory=datetime.utcnow)
    end_time: Optional[datetime] = None
    attributes: Dict[str, Any] = field(default_factory=dict)
    events: List[Dict[str, Any]] = field(default_factory=list)
    status: str = "ok"

    def end(self, status: str = "ok") -> None:
        """
        End the span.
        
        Args:
            status: Span status
        """
        self.end_time = datetime.utcnow()
        self.status = status

    def add_event(self, name: str, attributes: Optional[Dict[str, Any]] = None) -> None:
        """
        Add an event to the span.
        
        Args:
            name: Event name
            attributes: Event attributes
        """
        self.events.append({
            "name": name,
            "timestamp": datetime.utcnow(),
            "attributes": attributes or {},
        })


class TraceManager(ABC):
    """
    Abstract base class for trace management.
    
    Provides distributed tracing capabilities for observability.
    
    Implementations can integrate with:
    - OpenTelemetry
    - Arize Phoenix
    - Jaeger
    - Zipkin
    """

    @abstractmethod
    async def start_trace(
        self,
        name: str,
        attributes: Optional[Dict[str, Any]] = None,
    ) -> Span:
        """
        Start a new trace.
        
        Args:
            name: Trace name
            attributes: Trace attributes
            
        Returns:
            Root span
        """
        raise NotImplementedError

    @abstractmethod
    async def start_span(
        self,
        name: str,
        parent_span: Optional[Span] = None,
        attributes: Optional[Dict[str, Any]] = None,
    ) -> Span:
        """
        Start a new span.
        
        Args:
            name: Span name
            parent_span: Optional parent span
            attributes: Span attributes
            
        Returns:
            New span
        """
        raise NotImplementedError

    @abstractmethod
    async def end_span(
        self,
        span: Span,
        status: str = "ok",
    ) -> None:
        """
        End a span.
        
        Args:
            span: Span to end
            status: Span status
        """
        raise NotImplementedError

    @abstractmethod
    async def trace_execution(
        self,
        execution_id: UUID,
        metadata: Dict[str, Any],
    ) -> None:
        """
        Trace an execution.
        
        Args:
            execution_id: Execution identifier
            metadata: Execution metadata
        """
        raise NotImplementedError


class InMemoryTraceManager(TraceManager):
    """
    In-memory trace manager for testing and development.
    
    Stores traces in memory without external dependencies.
    """

    def __init__(self) -> None:
        """Initialize in-memory trace manager."""
        self.traces: List[Span] = []
        self.logger = logger.bind(manager="in_memory")

    async def start_trace(
        self,
        name: str,
        attributes: Optional[Dict[str, Any]] = None,
    ) -> Span:
        """Start a new trace."""
        span = Span(name=name, attributes=attributes or {})
        self.traces.append(span)
        self.logger.debug("trace_started", trace_id=span.trace_id, name=name)
        return span

    async def start_span(
        self,
        name: str,
        parent_span: Optional[Span] = None,
        attributes: Optional[Dict[str, Any]] = None,
    ) -> Span:
        """Start a new span."""
        trace_id = parent_span.trace_id if parent_span else uuid4()
        span = Span(name=name, trace_id=trace_id, attributes=attributes or {})
        self.traces.append(span)
        self.logger.debug("span_started", span_id=span.span_id, name=name)
        return span

    async def end_span(
        self,
        span: Span,
        status: str = "ok",
    ) -> None:
        """End a span."""
        span.end(status=status)
        self.logger.debug("span_ended", span_id=span.span_id, status=status)

    async def trace_execution(
        self,
        execution_id: UUID,
        metadata: Dict[str, Any],
    ) -> None:
        """Trace an execution."""
        self.logger.debug("execution_traced", execution_id=execution_id)

    def get_traces(self, trace_id: Optional[UUID] = None) -> List[Span]:
        """
        Get recorded traces.
        
        Args:
            trace_id: Optional trace ID filter
            
        Returns:
            List of spans
        """
        if trace_id:
            return [s for s in self.traces if s.trace_id == trace_id]
        return self.traces

    def clear(self) -> None:
        """Clear all recorded traces."""
        self.traces.clear()
        self.logger.info("traces_cleared")
