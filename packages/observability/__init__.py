"""
Observability package — Phoenix-backed distributed tracing, metrics,
evaluation, and debugging infrastructure for the Agentic RAG platform.

<<<<<<< HEAD
Public surface:
    ObservabilityManager   — single entry point for all instrumentation
    PhoenixTraceManager    — OTel + Phoenix trace manager
    OTelMetricsCollector   — OTel metrics collector
    ObservabilityConfig    — YAML-driven configuration
    trace_agent            — decorator for agent spans
    trace_tool             — decorator for tool spans
    trace_llm              — decorator for LLM call spans
    trace_retrieval        — decorator for retrieval spans
    trace_reranker         — decorator for reranker spans
    trace_pipeline         — decorator for pipeline spans
"""

from packages.observability.config import ObservabilityConfig, load_observability_config
from packages.observability.manager import ObservabilityManager
from packages.observability.tracing.phoenix_trace_manager import PhoenixTraceManager
from packages.observability.metrics.otel_metrics import OTelMetricsCollector
from packages.observability.decorators import (
    trace_agent,
    trace_tool,
    trace_llm,
    trace_retrieval,
    trace_reranker,
    trace_pipeline,
)
=======
Architecture:
  - All instrumentation goes through ObservabilityManager (single entry point).
  - Business logic never imports OTel or Phoenix SDK directly.
  - Decorators (@trace_agent, @trace_tool, etc.) are the primary integration surface.
  - Config-driven: all behaviour controlled by ObservabilityConfig / YAML.
  - Graceful degradation: tracing failures never crash the pipeline.

Public surface:
    ObservabilityManager   — single entry point for all instrumentation
    ObservabilityConfig    — YAML-driven configuration
    setup_observability    — bootstrap function (call once at startup)
    trace_agent            — decorator: wraps an agent method with a span
    trace_tool             — decorator: wraps a tool execution with a span
    trace_llm              — decorator: wraps an LLM call with a span
    trace_retrieval        — decorator: wraps a retrieval call with a span
    trace_reranker         — decorator: wraps a reranker call with a span
    trace_pipeline         — decorator: wraps a pipeline/orchestrator call
    SpanAttributes         — canonical attribute key constants
"""

from packages.observability.attributes import SpanAttributes
from packages.observability.config import ObservabilityConfig, load_observability_config
from packages.observability.decorators import (
    trace_agent,
    trace_llm,
    trace_pipeline,
    trace_reranker,
    trace_retrieval,
    trace_tool,
)
from packages.observability.manager import ObservabilityManager, setup_observability
from packages.observability.tracing.span_builder import SpanBuilder, start_span
from packages.observability.evaluation import DatasetGenerator, EvaluationPipeline
from packages.observability.experiments import ExperimentTracker
from packages.observability.logging_setup import setup_logging
from packages.observability.instrumentation import instrument_agents
>>>>>>> develop

__all__ = [
    "ObservabilityConfig",
    "load_observability_config",
    "ObservabilityManager",
<<<<<<< HEAD
    "PhoenixTraceManager",
    "OTelMetricsCollector",
=======
    "setup_observability",
    "SpanAttributes",
>>>>>>> develop
    "trace_agent",
    "trace_tool",
    "trace_llm",
    "trace_retrieval",
    "trace_reranker",
    "trace_pipeline",
<<<<<<< HEAD
=======
    "SpanBuilder",
    "start_span",
    "DatasetGenerator",
    "EvaluationPipeline",
    "ExperimentTracker",
    "setup_logging",
    "instrument_agents",
>>>>>>> develop
]
