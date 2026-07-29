# AgenticRAG Docs

This documentation set tracks the current codebase instead of the original scaffold.

## Runtime Overview

The active runtime is centered around `apps/api/main.py` and the packages under `packages/`.

- The public surface is a FastAPI app mounted under `/api/v1`.
- Query execution flows through the orchestrator, retrieval pipeline, reranking, and generation.
- Ingestion flows through the orchestrator, planner, parsing, chunking, and embedding stages.
- Observability is bootstrapped at app startup and exports traces and evaluation data to Phoenix and OpenTelemetry.

## Current Local Stack

The main local development path today is:

- API service in `apps/api`
- Qdrant for vector retrieval
- Elasticsearch for sparse retrieval
- Arize Phoenix for tracing and evaluation visibility
- Optional local Ollama models for generation, embeddings, and evaluation judges

## Stable Entry Points

- [Quick Start](QUICKSTART.md)
- [Ingestion Architecture](ingestion-architecture-current.md)
- [Query Pipeline Execution Flow](Query%20pipeline(execution%20flow).md)
- [Document Ingestion Execution Flow](Document%20ingestion(execution%20flow).md)
- [Query Transform Agent](query_transform_agent.md)
- [Observability](observability.md)

## API Surface

The current API routes are mounted under `/api/v1`:

- `GET /health`
- `GET /ready`
- `GET /live`
- `POST /query`
- `GET /query/{query_id}`
- `POST /ingest`
- `POST /ingest/upload`
- `GET /ingest/{ingestion_id}`

`GET /query/{query_id}` currently returns a minimal placeholder status payload rather than persisted execution state.

## Documentation Policy

These docs are intended to stay code-grounded:

- Keep operational and architecture docs that map directly to current code paths.
- Prefer the README or focused docs over historical delivery trackers.
- Remove speculative or scaffold-era docs when they stop matching the repository.
