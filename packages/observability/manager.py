"""
ObservabilityManager — single entry point for all platform instrumentation.

Business logic NEVER imports OTel or Phoenix directly.
Everything goes through this class.

Responsibilities:
  - Bootstrap OTel TracerProvider + MeterProvider at startup
  - Provide named tracers for each component
  - Expose high-level log_* methods for structured span creation
  - Manage graceful degradation when Phoenix is unavailable
  - Provide the Redactor for privacy-safe attribute writing

Usage::

    # At application startup (once):
    manager = setup_observability(config)

    # In any component:
    with manager.span("agent.query_transform", SpanAttributes.KIND_AGENT) as sb:
        sb.set(SpanAttributes.AGENT_NAME, "QueryTransformAgent")
        sb.set(SpanAttributes.RAG_QUERY_TEXT, query)
        # ... do work ...

    # Or use the high-level helpers:
    await manager.log_llm_call(
        provider="openai", model="gpt-4o-mini",
        prompt="...", response="...", tokens=150, latency_ms=320.0
    )
"""

from __future__ import annotations

from collections.abc import AsyncGenerator, Generator
from contextlib import asynccontextmanager, contextmanager
from typing import Any

import structlog
from opentelemetry import trace
from opentelemetry.trace import SpanKind

from packages.core.metrics import InMemoryMetricsCollector, MetricsCollector
from packages.observability.attributes import SpanAttributes
from packages.observability.config import ObservabilityConfig, load_observability_config
from packages.observability.metrics.otel_metrics import OTelMetricsCollector
from packages.observability.metrics.prometheus_metrics import PrometheusMetricsCollector
from packages.observability.privacy import Redactor
from packages.observability.tracing.provider import (
    TracerProvider,
    build_tracer_provider,
    shutdown_tracer_provider,
)
from packages.observability.tracing.span_builder import SpanBuilder, start_span

logger = structlog.get_logger(__name__)

# Module-level singleton
_manager: ObservabilityManager | None = None


class ObservabilityManager:
    """
    Central observability facade for the Agentic RAG platform.

    All instrumentation in the platform goes through this class.
    It owns the OTel TracerProvider, MetricsCollector, Redactor, and high-level helpers.

    Instantiate once at startup via setup_observability().
    """

    def __init__(
        self,
        config: ObservabilityConfig,
        tracer_provider: TracerProvider,
        metrics_collector: MetricsCollector,
    ) -> None:
        self._config = config
        self._tracer_provider = tracer_provider
        self._metrics_collector = metrics_collector
        self._redactor = Redactor(config.privacy)
        self._tracers: dict[str, trace.Tracer] = {}
        self.logger = logger.bind(component="observability_manager")

    # ------------------------------------------------------------------
    # Metrics Access
    # ------------------------------------------------------------------

    @property
    def metrics(self) -> MetricsCollector:
        """Get the metrics collector."""
        return self._metrics_collector

    async def log_llm_metrics(
        self,
        provider: str,
        model: str,
        latency_ms: float,
        tokens: int = 0,
        success: bool = True,
    ) -> None:
        """Record metrics for an LLM call."""
        tags = {"provider": provider, "model": model}
        await self._metrics_collector.record_latency("llm.latency", latency_ms, tags)
        if tokens > 0:
            await self._metrics_collector.record_counter("llm.tokens", float(tokens), tags)

        status = "success" if success else "error"
        await self._metrics_collector.record_counter(
            "llm.calls", 1.0, {**tags, "status": status}
        )

    async def log_agent_metrics(
        self,
        agent_name: str,
        latency_ms: float,
        success: bool = True,
    ) -> None:
        """Record metrics for an agent execution."""
        tags = {"agent": agent_name}
        await self._metrics_collector.record_latency("agent.latency", latency_ms, tags)

        status = "success" if success else "error"
        await self._metrics_collector.record_counter(
            "agent.executions", 1.0, {**tags, "status": status}
        )

    # ------------------------------------------------------------------
    # Tracer access
    # ------------------------------------------------------------------

    def get_tracer(self, scope: str) -> trace.Tracer:
        """
        Get a named OTel tracer for an instrumentation scope.

        Args:
            scope: Scope name (e.g. "rag.agent", "rag.retrieval").

        Returns:
            OTel Tracer.
        """
        if scope not in self._tracers:
            self._tracers[scope] = self._tracer_provider.get_tracer(
                scope, self._config.service_version
            )
        return self._tracers[scope]

    # ------------------------------------------------------------------
    # Generic span context manager
    # ------------------------------------------------------------------

    @contextmanager
    def span(
        self,
        name: str,
        kind: SpanKind = SpanKind.INTERNAL,
        scope: str = "rag.platform",
        attributes: dict[str, Any] | None = None,
    ) -> Generator[SpanBuilder, None, None]:
        """
        Start a span and yield a SpanBuilder.

        Automatically ends the span on exit.
        Tracing failures are caught and logged — never propagated.

        Args:
            name:       Span name.
            kind:       OTel SpanKind.
            scope:      Instrumentation scope name.
            attributes: Initial attributes.

        Yields:
            SpanBuilder for setting attributes and events.
        """
        if not self._config.tracing.enabled:
            # Yield a no-op builder
            noop_span = trace.NonRecordingSpan(trace.INVALID_SPAN_CONTEXT)
            yield SpanBuilder(noop_span, redactor=self._redactor)
            return

        tracer = self.get_tracer(scope)
        try:
            with start_span(
                tracer, name, kind=kind,
                redactor=self._redactor,
                attributes=attributes,
            ) as sb:
                yield sb
        except Exception:
            raise  # span_builder already recorded the exception

    @asynccontextmanager
    async def async_span(
        self,
        name: str,
        kind: SpanKind = SpanKind.INTERNAL,
        scope: str = "rag.platform",
        attributes: dict[str, Any] | None = None,
    ) -> AsyncGenerator[SpanBuilder, None]:
        """
        Async version of span() for use in async functions.

        OTel context propagation works correctly across await boundaries
        via Python's contextvars — no special handling needed.
        """
        with self.span(name, kind=kind, scope=scope, attributes=attributes) as sb:
            yield sb

    # ------------------------------------------------------------------
    # High-level instrumentation helpers
    # ------------------------------------------------------------------

    @contextmanager
    def trace_agent_execution(
        self,
        agent_name: str,
        agent_id: str,
        execution_id: str | None = None,
        request_id: str | None = None,
    ) -> Generator[SpanBuilder, None, None]:
        """
        Span for a full agent execution.

        Args:
            agent_name:   Human-readable agent name.
            agent_id:     Agent instance UUID.
            execution_id: Execution context ID.
            request_id:   Request ID for correlation.

        Yields:
            SpanBuilder.
        """
        attrs = {
            SpanAttributes.AGENT_NAME: agent_name,
            SpanAttributes.AGENT_ID: agent_id,
            SpanAttributes.TRACE_TYPE: "agent",
        }
        if execution_id:
            attrs[SpanAttributes.EXECUTION_ID] = execution_id
        if request_id:
            attrs[SpanAttributes.REQUEST_ID] = request_id

        with self.span(
            f"{SpanAttributes.KIND_AGENT}.{agent_name}",
            kind=SpanKind.INTERNAL,
            scope="rag.agent",
            attributes=attrs,
        ) as sb:
            yield sb

    @contextmanager
    def trace_tool_execution(
        self,
        tool_name: str,
        request_id: str | None = None,
    ) -> Generator[SpanBuilder, None, None]:
        """
        Span for a single QueryTransform tool execution.

        Args:
            tool_name:  Tool name.
            request_id: Request ID for correlation.

        Yields:
            SpanBuilder.
        """
        attrs: dict[str, Any] = {SpanAttributes.TOOL_NAME: tool_name}
        if request_id:
            attrs[SpanAttributes.REQUEST_ID] = request_id

        with self.span(
            f"{SpanAttributes.KIND_TOOL}.{tool_name}",
            scope="rag.tool",
            attributes=attrs,
        ) as sb:
            yield sb

    @contextmanager
    def trace_llm_call(
        self,
        provider: str,
        model: str,
        prompt_key: str | None = None,
    ) -> Generator[SpanBuilder, None, None]:
        """
        Span for an LLM API call.

        Args:
            provider:   LLM provider name (openai, anthropic, etc.).
            model:      Model identifier.
            prompt_key: Prompt template key for version tracking.

        Yields:
            SpanBuilder.
        """
        attrs: dict[str, Any] = {
            SpanAttributes.LLM_PROVIDER: provider,
            SpanAttributes.LLM_MODEL: model,
        }
        if prompt_key:
            attrs[SpanAttributes.LLM_PROMPT_TEMPLATE_KEY] = prompt_key

        with self.span(
            f"{SpanAttributes.KIND_LLM}.{provider}.{model}",
            kind=SpanKind.CLIENT,
            scope="rag.llm",
            attributes=attrs,
        ) as sb:
            yield sb

    @contextmanager
    def trace_retrieval(
        self,
        retrieval_type: str,
        index_name: str | None = None,
        top_k: int | None = None,
    ) -> Generator[SpanBuilder, None, None]:
        """
        Span for a retrieval operation.

        Args:
            retrieval_type: dense | sparse | hybrid | graph | parent_child
            index_name:     Vector store index name.
            top_k:          Number of results requested.

        Yields:
            SpanBuilder.
        """
        attrs: dict[str, Any] = {SpanAttributes.RETRIEVAL_TYPE: retrieval_type}
        if index_name:
            attrs[SpanAttributes.RETRIEVAL_INDEX_NAME] = index_name
        if top_k is not None:
            attrs[SpanAttributes.RETRIEVAL_TOP_K] = top_k

        with self.span(
            f"{SpanAttributes.KIND_RETRIEVAL}.{retrieval_type}",
            kind=SpanKind.CLIENT,
            scope="rag.retrieval",
            attributes=attrs,
        ) as sb:
            yield sb

    @contextmanager
    def trace_reranker(
        self,
        reranker_type: str,
        model: str | None = None,
    ) -> Generator[SpanBuilder, None, None]:
        """
        Span for a reranking operation.

        Args:
            reranker_type: cross_encoder | llm | colbert | flashrank
            model:         Model identifier.

        Yields:
            SpanBuilder.
        """
        attrs: dict[str, Any] = {SpanAttributes.RERANKER_TYPE: reranker_type}
        if model:
            attrs[SpanAttributes.RERANKER_MODEL] = model

        with self.span(
            f"{SpanAttributes.KIND_RERANKER}.{reranker_type}",
            scope="rag.reranker",
            attributes=attrs,
        ) as sb:
            yield sb

    @contextmanager
    def trace_pipeline(
        self,
        pipeline_name: str,
        execution_id: str | None = None,
    ) -> Generator[SpanBuilder, None, None]:
        """
        Root span for a full pipeline execution (query or ingestion).

        Args:
            pipeline_name: Human-readable pipeline name.
            execution_id:  Execution context ID.

        Yields:
            SpanBuilder.
        """
        attrs: dict[str, Any] = {SpanAttributes.PIPELINE_NAME: pipeline_name}
        if execution_id:
            attrs[SpanAttributes.EXECUTION_ID] = execution_id

        with self.span(
            f"{SpanAttributes.KIND_PIPELINE}.{pipeline_name}",
            kind=SpanKind.SERVER,
            scope="rag.pipeline",
            attributes=attrs,
        ) as sb:
            yield sb

    @contextmanager
    def trace_ingestion(
        self,
        document_count: int,
        parser_strategy: str | None = None,
        chunking_strategy: str | None = None,
        embedding_strategy: str | None = None,
    ) -> Generator[SpanBuilder, None, None]:
        """
        Span for a document ingestion pipeline.

        Yields:
            SpanBuilder.
        """
        attrs: dict[str, Any] = {
            SpanAttributes.INGESTION_DOCUMENT_COUNT: document_count,
        }
        if parser_strategy:
            attrs[SpanAttributes.INGESTION_PARSER_STRATEGY] = parser_strategy
        if chunking_strategy:
            attrs[SpanAttributes.INGESTION_CHUNKING_STRATEGY] = chunking_strategy
        if embedding_strategy:
            attrs[SpanAttributes.INGESTION_EMBEDDING_STRATEGY] = embedding_strategy

        with self.span(
            SpanAttributes.KIND_INGESTION,
            kind=SpanKind.INTERNAL,
            scope="rag.ingestion",
            attributes=attrs,
        ) as sb:
            yield sb

    @contextmanager
    def trace_generation(
        self,
        strategy: str | None = None,
    ) -> Generator[SpanBuilder, None, None]:
        """
        Span for a response generation step.

        Yields:
            SpanBuilder.
        """
        attrs: dict[str, Any] = {}
        if strategy:
            attrs[SpanAttributes.GENERATION_STRATEGY] = strategy

        with self.span(
            SpanAttributes.KIND_GENERATION,
            scope="rag.generation",
            attributes=attrs,
        ) as sb:
            yield sb

    @contextmanager
    def trace_evaluation(
        self,
        eval_type: str,
    ) -> Generator[SpanBuilder, None, None]:
        """
        Span for an evaluation step.

        Args:
            eval_type: ragas | hallucination | faithfulness | human

        Yields:
            SpanBuilder.
        """
        with self.span(
            f"{SpanAttributes.KIND_EVALUATION}.{eval_type}",
            scope="rag.evaluation",
            attributes={SpanAttributes.EVAL_TYPE: eval_type},
        ) as sb:
            yield sb

    @contextmanager
    def trace_context_construction(
        self,
        chunks: list[dict],
        scores: list[float],
        max_tokens: int = 4096,
        model: str | None = None,
        token_counts: list[int] | None = None,
    ) -> Generator[tuple[SpanBuilder, list[dict], list[dict]], None, None]:
        """
        Span for context construction (chunk selection for the LLM prompt).

        Automatically selects chunks within max_tokens budget, captures
        selected and discarded chunks, and emits truncation events.

        Args:
            chunks:       Reranked chunks to select from.
            scores:       Rerank/retrieval scores aligned with chunks.
            max_tokens:   Token budget for the context window.
            model:        Model name (for context in traces).
            token_counts: Pre-computed per-chunk token counts (optional).

        Yields:
            Tuple of (SpanBuilder, selected_chunks, discarded_chunks).
        """
        from packages.observability.tracing.context_builder_spans import (
            trace_context_construction as _trace_ctx,
        )

        attrs: dict[str, Any] = {}
        if model:
            attrs[SpanAttributes.LLM_MODEL] = model

        with self.span(
            "context.build",
            scope="rag.context",
            attributes=attrs,
        ) as sb:
            selected, discarded = _trace_ctx(
                sb=sb,
                chunks=chunks,
                scores=scores,
                max_tokens=max_tokens,
                model=model,
                token_counts=token_counts,
            )
            yield sb, selected, discarded

    def log_reranker_delta(
        self,
        sb: SpanBuilder,
        pre_rerank_chunks: list[dict],
        pre_rerank_scores: list[float],
        post_rerank_chunks: list[dict],
        post_rerank_scores: list[float],
    ) -> None:
        """
        Attach reranker ranking delta to an existing span.

        Captures which chunks moved up/down and by how much,
        enabling analysis of retrieval vs. reranking quality.

        Args:
            sb:                  SpanBuilder for the reranker span.
            pre_rerank_chunks:   Chunks in original retrieval order.
            pre_rerank_scores:   Retrieval scores.
            post_rerank_chunks:  Chunks after reranking.
            post_rerank_scores:  Reranker scores.
        """
        from packages.observability.tracing.context_builder_spans import (
            trace_reranker_delta,
        )
        trace_reranker_delta(
            sb=sb,
            pre_rerank_chunks=pre_rerank_chunks,
            pre_rerank_scores=pre_rerank_scores,
            post_rerank_chunks=post_rerank_chunks,
            post_rerank_scores=post_rerank_scores,
        )

    # ------------------------------------------------------------------
    # Chunk attribution helper
    # ------------------------------------------------------------------

    def log_retrieved_chunks(
        self,
        sb: SpanBuilder,
        chunks: list[dict[str, Any]],
    ) -> None:
        """
        Attach retrieved chunk metadata to an existing span.

        Args:
            sb:     SpanBuilder for the retrieval span.
            chunks: List of chunk dicts with id, score, source, etc.
        """
        if not self._config.tracing.capture_retrieved_chunks:
            return

        # Truncate to avoid huge spans
        max_chunks = 20
        chunk_summary = []
        for i, chunk in enumerate(chunks[:max_chunks]):
            chunk_summary.append({
                "rank": i,
                "id": chunk.get("id", ""),
                "score": round(float(chunk.get("score", 0.0)), 4),
                "source": chunk.get("source", ""),
                "preview": str(chunk.get("content", ""))[:200],
            })

        sb.set_json(SpanAttributes.RETRIEVAL_CHUNKS, chunk_summary)
        sb.set(SpanAttributes.RETRIEVAL_NUM_RESULTS, len(chunks))

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    def shutdown(self) -> None:
        """Flush all pending spans and metrics, then shut down."""
        self.logger.info("observability_manager_shutdown")
        shutdown_tracer_provider()

    @property
    def config(self) -> ObservabilityConfig:
        """Return the observability configuration."""
        return self._config

    @property
    def redactor(self) -> Redactor:
        """Return the privacy redactor."""
        return self._redactor


# ---------------------------------------------------------------------------
# Bootstrap function
# ---------------------------------------------------------------------------


def setup_observability(
    config: ObservabilityConfig | None = None,
) -> ObservabilityManager:
    """
    Bootstrap the observability infrastructure.

    Call this ONCE at application startup (e.g. in FastAPI lifespan).
    Subsequent calls return the existing singleton.

    Args:
        config: Observability configuration. Loads from YAML if None.

    Returns:
        ObservabilityManager singleton.
    """
    global _manager

    if _manager is not None:
        return _manager

    if config is None:
        config = load_observability_config()

    tracer_provider = build_tracer_provider(config)

    # Initialize metrics collector based on config
    metrics_collector: MetricsCollector
    if not config.metrics.enabled:
        metrics_collector = InMemoryMetricsCollector()
    elif config.metrics.expose_prometheus:
        metrics_collector = PrometheusMetricsCollector()
    else:
        metrics_collector = OTelMetricsCollector(config)

    _manager = ObservabilityManager(
        config=config, 
        tracer_provider=tracer_provider,
        metrics_collector=metrics_collector
    )

    # Initialize logging with trace correlation
    from packages.observability.logging_setup import setup_logging
    setup_logging(config)

    # Apply global agent instrumentation
    from packages.observability.instrumentation import instrument_agents
    instrument_agents()

    logger.info(
        "observability_setup_complete",

        service=config.service_name,
        environment=config.environment,
        phoenix_enabled=config.phoenix.enabled,
        tracing_enabled=config.tracing.enabled,
        metrics_enabled=config.metrics.enabled,
        metrics_backend=type(metrics_collector).__name__,
    )

    return _manager


def get_observability_manager() -> ObservabilityManager:
    """
    Get the global ObservabilityManager.

    Raises:
        RuntimeError: If setup_observability() has not been called.
    """
    if _manager is None:
        raise RuntimeError(
            "ObservabilityManager not initialised. "
            "Call setup_observability() at application startup."
        )
    return _manager
