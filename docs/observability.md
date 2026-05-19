# Observability in Agentic RAG Platform

This document describes the architecture, implementation, and usage of the observability module in the Agentic RAG platform.

## Overview

The observability module provides production-grade distributed tracing, metrics collection, structured logging, and evaluation infrastructure. It is designed to give full visibility into the execution of complex, multi-step agentic pipelines.

### Key Components

1.  **ObservabilityManager**: The central facade for all instrumentation. It manages the OpenTelemetry SDK, provides named tracers, and handles high-level telemetry events.
2.  **Arize Phoenix Integration**: All traces and evaluation datasets are exported to Arize Phoenix for visual debugging, performance analysis, and experiment tracking.
3.  **MetricsCollector**: Collects and emits metrics to OTLP (Phoenix) or Prometheus.
4.  **Evaluation Framework**: A comprehensive system for offline and online evaluation of RAG quality (Retrieval Relevance, Hallucination, Faithfulness, etc.).
5.  **Experiment Tracker**: Manages A/B testing of different RAG strategies and detects performance regressions.

## Architecture

```mermaid
graph TD
    A[Business Logic] --> B[Observability Decorators]
    B --> C[ObservabilityManager]
    C --> D[OpenTelemetry SDK]
    D --> E[OTLP Exporter]
    E --> F[Arize Phoenix]
    C --> G[MetricsCollector]
    G --> H[Prometheus / OTLP]
    C --> I[Redactor]
    I --> D
```

## Usage

### Tracing Agents

Use the `@trace_agent` decorator on any `BaseAgent` subclass:

```python
@trace_agent(name="MyCustomAgent")
async def _execute_internal(self, input_data, context, tool):
    # Tracing, latency, and success/failure are captured automatically
    ...
```

### Tracing LLM Calls

Use the `@trace_llm` decorator for direct LLM client calls:

```python
@trace_llm(provider="openai", model="gpt-4o")
async def complete(self, prompt, ...):
    ...
```

### Structured Logging

The platform uses `structlog` for JSON-formatted logs with trace correlation:

```python
import structlog
logger = structlog.get_logger(__name__)

logger.info("something_happened", extra_field="value")
# Output: {"event": "something_happened", "extra_field": "value", "trace_id": "...", "span_id": "..."}
```

## Evaluation Pipeline

The evaluation pipeline allows running multiple evaluators over a dataset:

```python
pipeline = EvaluationPipeline(
    evaluators=[
        RetrievalRelevanceEvaluator(),
        HallucinationEvaluator(),
    ]
)
report = await pipeline.run(dataset)
```

## Debugging Guide

1.  **Missing Traces**: Ensure `setup_observability()` is called at application startup.
2.  **PII in Logs**: Check `PrivacyConfig` and the `Redactor` settings.
3.  **Phoenix Connection**: Verify `otlp_http_endpoint` in your configuration.
4.  **No Metrics**: Check if `metrics.enabled` is True and the appropriate backend is configured.
```
