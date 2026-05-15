"""
Observability package — Phoenix-backed distributed tracing, metrics,
evaluation, and debugging infrastructure for the Agentic RAG platform.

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

__all__ = [
    "ObservabilityConfig",
    "load_observability_config",
    "ObservabilityManager",
    "PhoenixTraceManager",
    "OTelMetricsCollector",
    "trace_agent",
    "trace_tool",
    "trace_llm",
    "trace_retrieval",
    "trace_reranker",
    "trace_pipeline",
]
