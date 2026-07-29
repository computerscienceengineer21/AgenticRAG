# Observability

This repository bootstraps observability at API startup and uses it across the query, ingestion, retrieval, generation, and evaluation paths.

## Where It Starts

The FastAPI app creates observability during app construction and stores the manager on `app.state`.

The main entry points are:

- `apps/api/main.py`
- `packages.observability.config.load_observability_config(...)`
- `packages.observability.manager.setup_observability(...)`
- `packages.observability.middleware.instrument_fastapi(...)`

## Main Responsibilities

- Distributed tracing through OpenTelemetry
- Phoenix export for trace and evaluation visibility
- Metrics collection
- Structured logging with trace correlation
- Offline evaluation support
- Async per-query evaluation for live traffic when enabled

## Configuration Model

Observability configuration is loaded from `configs/observability.yaml` or `OBSERVABILITY_CONFIG_PATH`, then can be overridden by environment variables.

The main sections are:

- `phoenix`
- `tracing`
- `metrics`
- `privacy`
- `evaluation`
- `experiment`

Important evaluation flags in the current code:

- `evaluation.enabled`
- `evaluation.async_per_query_enabled`
- `evaluation.per_query_evaluators`
- `evaluation.judge_provider`
- `evaluation.judge_model`
- `evaluation.judge_base_url`

## Phoenix and OTLP

Phoenix is the primary local observability target.

- `PHOENIX_COLLECTOR_ENDPOINT` defaults to `http://localhost:6006`
- `OTEL_EXPORTER_OTLP_ENDPOINT` defaults to `http://localhost:4317`
- `OTEL_EXPORTER_OTLP_HTTP_ENDPOINT` defaults to `http://localhost:6006`

The default exporter protocol in the config model is HTTP.

## Live Query Evaluation

The current code supports non-blocking per-query evaluation through `packages/observability/evaluation/async_query_evaluator.py`.

When enabled, the evaluator schedules background work off the live query response path and can emit spans for:

- `context_precision`
- `groundedness`
- `answer_relevance`

Legacy evaluator names such as `retrieval_relevance`, `hallucination`, and `faithfulness` are mapped to the current names internally.

## Debugging Checklist

1. Missing traces: confirm the app is starting through `apps/api/main.py` and that observability setup is not bypassed.
2. Phoenix not receiving data: verify the collector and OTLP endpoints in config and local services.
3. Per-query evaluation not appearing: confirm `evaluation.async_per_query_enabled` is true and that the payload includes both query text and response text.
4. Sensitive data in telemetry: review `privacy.redaction_policy`, `privacy.sensitive_fields`, and payload capture settings.

## Related Docs

- [Quick Start](QUICKSTART.md)
- [Query Pipeline Execution Flow](Query%20pipeline(execution%20flow).md)
- [Ingestion Architecture](ingestion-architecture-current.md)
