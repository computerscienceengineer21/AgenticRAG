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
    PhoenixTraceManager    — OTel + Phoenix trace manager
    OTelMetricsCollector   — OTel metrics collector
    ObservabilityConfig    — YAML-driven configuration
    setup_observability    — bootstrap function (call once at startup)

    trace_agent            — decorator: wraps an agent method with a span
    trace_tool             — decorator: wraps a tool execution with a span
    trace_llm              — decorator: wraps an LLM call with a span
    trace_retrieval        — decorator: wraps a retrieval call with a span
    trace_reranker         — decorator: wraps a reranker call with a span
    trace_pipeline         — decorator: wraps a pipeline/orchestrator call

    SpanAttributes         — canonical attribute key constants
    SpanBuilder            — low-level span construction helper
    start_span             — context helper for manual spans

    DatasetGenerator       — evaluation dataset generation utilities
    EvaluationPipeline     — evaluation orchestration pipeline
    ExperimentTracker      — experiment tracking utilities

    setup_logging          — centralized logging bootstrap
    instrument_agents      — automatic agent instrumentation helpers
"""

from packages.observability.attributes import SpanAttributes
from packages.observability.config import (
    ObservabilityConfig,
    load_observability_config,
)
from packages.observability.decorators import (
    trace_agent,
    trace_llm,
    trace_pipeline,
    trace_reranker,
    trace_retrieval,
    trace_tool,
)
from packages.observability.evaluation import (
    AnswerRelevanceEvaluator,
    ContextPrecisionEvaluator,
    ContextRecallEvaluator,
    DatasetGenerator,
    EvaluationPipeline,
    FaithfulnessEvaluator,
    GroundednessEvaluator,
    HallucinationEvaluator,
    MRREvaluator,
    NDCGEvaluator,
    PrecisionAtKEvaluator,
    RecallAtKEvaluator,
    RetrievalRelevanceEvaluator,
    SyntheticDatasetGenerator,
)
from packages.observability.experiments import ExperimentTracker
from packages.observability.failure import FailureClassifier, FailureReport
from packages.observability.instrumentation import instrument_agents
from packages.observability.logging_setup import setup_logging
from packages.observability.manager import (
    ObservabilityManager,
    setup_observability,
)
from packages.observability.metrics.otel_metrics import OTelMetricsCollector
from packages.observability.replay import QueryReplayer, ReplayResult
from packages.observability.tracing.phoenix_trace_manager import (
    PhoenixTraceManager,
)
from packages.observability.tracing.span_builder import (
    SpanBuilder,
    start_span,
)

__all__ = [
    # Config
    "ObservabilityConfig",
    "load_observability_config",
    # Manager
    "ObservabilityManager",
    "PhoenixTraceManager",
    "OTelMetricsCollector",
    "setup_observability",
    # Attributes
    "SpanAttributes",
    # Decorators
    "trace_agent",
    "trace_tool",
    "trace_llm",
    "trace_retrieval",
    "trace_reranker",
    "trace_pipeline",
    # Span building
    "SpanBuilder",
    "start_span",
    # Evaluation — LLM judge
    "RetrievalRelevanceEvaluator",
    "HallucinationEvaluator",
    "FaithfulnessEvaluator",
    "AnswerRelevanceEvaluator",
    # Evaluation — ranking metrics
    "RecallAtKEvaluator",
    "PrecisionAtKEvaluator",
    "MRREvaluator",
    "NDCGEvaluator",
    # Evaluation — context quality
    "ContextPrecisionEvaluator",
    "ContextRecallEvaluator",
    "GroundednessEvaluator",
    # Pipeline & datasets
    "EvaluationPipeline",
    "DatasetGenerator",
    "SyntheticDatasetGenerator",
    # Experiments
    "ExperimentTracker",
    # Replay
    "QueryReplayer",
    "ReplayResult",
    # Failure analysis
    "FailureClassifier",
    "FailureReport",
    # Utilities
    "setup_logging",
    "instrument_agents",
]