"""
Observability package — Phoenix-backed distributed tracing, metrics,
evaluation, and debugging infrastructure for the Agentic RAG platform.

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

from packages.observability.config import ObservabilityConfig, load_observability_config
from packages.observability.manager import ObservabilityManager, setup_observability
from packages.observability.attributes import SpanAttributes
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
    "setup_observability",
    "SpanAttributes",
    "trace_agent",
    "trace_tool",
    "trace_llm",
    "trace_retrieval",
    "trace_reranker",
    "trace_pipeline",
]
