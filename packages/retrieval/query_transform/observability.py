"""
Observability layer for the QueryTransformAgent.

Provides:
  - QueryTransformTracer   — structured span-per-tool tracing
  - QueryTransformMetrics  — Prometheus-compatible metric definitions
  - AuditLogger            — immutable transformation audit trail
  - TokenUsageTracker      — per-request token accounting

All classes are designed to be injected — they have no global state.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional
from uuid import UUID

import structlog

from packages.retrieval.query_transform.schemas import (
    QueryTransformInput,
    QueryTransformOutput,
    ToolResult,
)

logger = structlog.get_logger(__name__)


# ---------------------------------------------------------------------------
# Audit trail
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class AuditEntry:
    """
    Immutable record of a single transformation event.

    Frozen so it cannot be mutated after creation.
    """

    request_id: UUID
    tool_name: str
    description: str
    before: str
    after: str
    timestamp: datetime = field(default_factory=lambda: datetime.now(tz=timezone.utc))
    extra: Dict[str, Any] = field(default_factory=dict)


class AuditLogger:
    """
    Append-only audit log for query transformations.

    Provides a tamper-evident record of every transformation applied
    during a request.  Entries are immutable (frozen dataclasses).

    Usage::

        audit = AuditLogger()
        audit.record(request_id, "query_rewrite", "Normalized", "old", "new")
        entries = audit.get_entries(request_id)
    """

    def __init__(self) -> None:
        self._entries: List[AuditEntry] = []

    def record(
        self,
        request_id: UUID,
        tool_name: str,
        description: str,
        before: str,
        after: str,
        extra: Optional[Dict[str, Any]] = None,
    ) -> None:
        """
        Record a transformation event.

        Args:
            request_id:  Request identifier for correlation.
            tool_name:   Name of the tool that made the change.
            description: Human-readable description of the change.
            before:      State before the transformation.
            after:       State after the transformation.
            extra:       Optional additional context.
        """
        entry = AuditEntry(
            request_id=request_id,
            tool_name=tool_name,
            description=description,
            before=before,
            after=after,
            extra=extra or {},
        )
        self._entries.append(entry)
        logger.debug(
            "audit_entry_recorded",
            request_id=str(request_id),
            tool=tool_name,
            description=description,
        )

    def get_entries(self, request_id: Optional[UUID] = None) -> List[AuditEntry]:
        """
        Retrieve audit entries.

        Args:
            request_id: If provided, filter to this request only.

        Returns:
            List of AuditEntry objects in insertion order.
        """
        if request_id is None:
            return list(self._entries)
        return [e for e in self._entries if e.request_id == request_id]

    def export_json(self, request_id: Optional[UUID] = None) -> str:
        """
        Export audit entries as a JSON string.

        Args:
            request_id: Optional filter.

        Returns:
            JSON-serialised audit trail.
        """
        entries = self.get_entries(request_id)
        return json.dumps(
            [
                {
                    "request_id": str(e.request_id),
                    "tool_name": e.tool_name,
                    "description": e.description,
                    "before": e.before,
                    "after": e.after,
                    "timestamp": e.timestamp.isoformat(),
                    "extra": e.extra,
                }
                for e in entries
            ],
            indent=2,
        )

    def clear(self) -> None:
        """Clear all entries (use in tests only)."""
        self._entries.clear()


# ---------------------------------------------------------------------------
# Token usage tracking
# ---------------------------------------------------------------------------


@dataclass
class TokenUsageRecord:
    """Token usage for a single tool execution."""

    request_id: UUID
    tool_name: str
    tokens_used: int
    timestamp: datetime = field(default_factory=lambda: datetime.now(tz=timezone.utc))


class TokenUsageTracker:
    """
    Tracks LLM token usage per request and per tool.

    Useful for cost attribution and budget enforcement.

    Usage::

        tracker = TokenUsageTracker()
        tracker.record(request_id, "query_rewrite", tokens=150)
        total = tracker.total_tokens(request_id)
    """

    def __init__(self) -> None:
        self._records: List[TokenUsageRecord] = []

    def record(self, request_id: UUID, tool_name: str, tokens: int) -> None:
        """
        Record token usage for a tool execution.

        Args:
            request_id: Request identifier.
            tool_name:  Tool that consumed the tokens.
            tokens:     Number of tokens used.
        """
        self._records.append(
            TokenUsageRecord(
                request_id=request_id,
                tool_name=tool_name,
                tokens_used=tokens,
            )
        )

    def total_tokens(self, request_id: Optional[UUID] = None) -> int:
        """
        Get total tokens used.

        Args:
            request_id: If provided, sum only for this request.

        Returns:
            Total token count.
        """
        records = self._records
        if request_id is not None:
            records = [r for r in records if r.request_id == request_id]
        return sum(r.tokens_used for r in records)

    def breakdown(self, request_id: UUID) -> Dict[str, int]:
        """
        Get per-tool token breakdown for a request.

        Args:
            request_id: Request identifier.

        Returns:
            Dict of tool_name -> tokens_used.
        """
        result: Dict[str, int] = {}
        for r in self._records:
            if r.request_id == request_id:
                result[r.tool_name] = result.get(r.tool_name, 0) + r.tokens_used
        return result

    def clear(self) -> None:
        """Clear all records (use in tests only)."""
        self._records.clear()


# ---------------------------------------------------------------------------
# Structured execution tracer
# ---------------------------------------------------------------------------


@dataclass
class ToolSpan:
    """Execution span for a single tool."""

    tool_name: str
    request_id: UUID
    start_time: datetime
    end_time: Optional[datetime] = None
    success: Optional[bool] = None
    error: Optional[str] = None
    latency_ms: float = 0.0
    metadata: Dict[str, Any] = field(default_factory=dict)

    def finish(self, result: ToolResult) -> None:
        """Close the span with a ToolResult."""
        self.end_time = datetime.now(tz=timezone.utc)
        self.success = result.success
        self.error = result.error
        self.latency_ms = result.latency_ms
        self.metadata = result.metadata


class QueryTransformTracer:
    """
    Lightweight tracer for QueryTransformAgent executions.

    Creates one span per tool execution and one root span per request.
    Integrates with structlog for structured log output.

    For production use, replace with an OpenTelemetry-backed implementation.

    Usage::

        tracer = QueryTransformTracer()
        span = tracer.start_tool_span("query_rewrite", request_id)
        # ... tool runs ...
        tracer.finish_tool_span(span, tool_result)
        tracer.log_request_summary(request_id, output)
    """

    def __init__(self) -> None:
        self._spans: List[ToolSpan] = []

    def start_tool_span(self, tool_name: str, request_id: UUID) -> ToolSpan:
        """
        Start a tool execution span.

        Args:
            tool_name:  Name of the tool starting execution.
            request_id: Request identifier for correlation.

        Returns:
            Open ToolSpan (must be closed with finish_tool_span).
        """
        span = ToolSpan(
            tool_name=tool_name,
            request_id=request_id,
            start_time=datetime.now(tz=timezone.utc),
        )
        self._spans.append(span)
        logger.debug("tool_span_started", tool=tool_name, request_id=str(request_id))
        return span

    def finish_tool_span(self, span: ToolSpan, result: ToolResult) -> None:
        """
        Close a tool execution span.

        Args:
            span:   The open span to close.
            result: ToolResult from the tool execution.
        """
        span.finish(result)
        log = logger.bind(
            tool=span.tool_name,
            request_id=str(span.request_id),
            latency_ms=round(span.latency_ms, 2),
            success=span.success,
        )
        if span.success:
            log.info("tool_span_finished")
        else:
            log.warning("tool_span_finished_with_error", error=span.error)

    def log_request_summary(
        self,
        request_id: UUID,
        output: QueryTransformOutput,
        total_latency_ms: float,
        total_tokens: int,
    ) -> None:
        """
        Emit a structured summary log for a completed request.

        Args:
            request_id:       Request identifier.
            output:           Final QueryTransformOutput.
            total_latency_ms: Wall-clock time for the full pipeline.
            total_tokens:     Total LLM tokens consumed.
        """
        logger.info(
            "query_transform_request_summary",
            request_id=str(request_id),
            normalized_query=output.normalized_query[:100],
            num_rewrites=len(output.rewritten_queries),
            num_keywords=len(output.keyword_queries),
            num_semantic=len(output.semantic_queries),
            num_decomposed=len(output.decomposed_queries),
            retrieval_strategy=output.retrieval_strategy.value,
            confidence=round(output.confidence_score, 3),
            ambiguity=round(output.ambiguity_score, 3),
            applied_tools=output.applied_tools,
            total_latency_ms=round(total_latency_ms, 2),
            total_tokens=total_tokens,
            has_hyde=output.hypothetical_document is not None,
            has_temporal=output.temporal_constraint is not None,
            num_metadata_filters=len(output.metadata_filters),
        )

    def get_spans(self, request_id: Optional[UUID] = None) -> List[ToolSpan]:
        """
        Get recorded spans.

        Args:
            request_id: Optional filter.

        Returns:
            List of ToolSpan objects.
        """
        if request_id is None:
            return list(self._spans)
        return [s for s in self._spans if s.request_id == request_id]

    def clear(self) -> None:
        """Clear all spans (use in tests only)."""
        self._spans.clear()


# ---------------------------------------------------------------------------
# Prometheus-compatible metric definitions (descriptors only)
# ---------------------------------------------------------------------------


class QueryTransformMetrics:
    """
    Metric name constants and documentation for the QueryTransformAgent.

    These are descriptors only — actual metric emission is done via
    MetricsCollector.  This class serves as a single source of truth
    for metric names and their semantics.

    Usage::

        await metrics_collector.record_latency(
            QueryTransformMetrics.PIPELINE_LATENCY_MS, elapsed_ms
        )
    """

    # Counters
    EXECUTIONS_TOTAL = "query_transform.executions_total"
    TOOL_EXECUTIONS_TOTAL = "query_transform.tool_executions_total"
    TOOL_FAILURES_TOTAL = "query_transform.tool_failures_total"
    RETRIES_TOTAL = "query_transform.llm_retries_total"

    # Histograms / latency
    PIPELINE_LATENCY_MS = "query_transform.pipeline_latency_ms"
    TOOL_LATENCY_MS = "query_transform.tool_latency_ms"

    # Gauges
    TOKENS_USED = "query_transform.tokens_used"
    CONFIDENCE_SCORE = "query_transform.confidence_score"
    AMBIGUITY_SCORE = "query_transform.ambiguity_score"
    NUM_REWRITES = "query_transform.num_rewritten_queries"
    NUM_KEYWORDS = "query_transform.num_keyword_queries"

    # Labels (tag keys)
    LABEL_TOOL = "tool"
    LABEL_STRATEGY = "retrieval_strategy"
    LABEL_PROVIDER = "llm_provider"
    LABEL_SUCCESS = "success"
