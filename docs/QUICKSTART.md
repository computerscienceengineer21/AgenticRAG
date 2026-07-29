# Quick Start

This guide reflects the current local development path in the repository.

## Prerequisites

- Python 3.12+
- [uv](https://github.com/astral-sh/uv)
- Docker with `docker compose`
- Optional but recommended: local Ollama at `http://localhost:11434`

## Install

```bash
uv venv
uv pip install -e ".[dev,test,docs,lint]"
```

If you prefer the bootstrap flow:

```bash
bash scripts/setup.sh
```

That script creates `.venv`, installs dependencies, creates a default `.env` when missing, starts the main local services, starts the API, and waits for the health endpoint.

## Minimal Environment

```bash
OLLAMA_BASE_URL=http://localhost:11434
OLLAMA_MODEL=gemma4:31b-cloud
OLLAMA_EMBEDDING_BASE_URL=https://your-ollama-host.example.com
OLLAMA_EMBEDDING_MODEL=bge-m3

QDRANT_URL=http://localhost:6333
ELASTICSEARCH_URL=http://localhost:9200
ELASTICSEARCH_INDEX_NAME=chunks

PHOENIX_COLLECTOR_ENDPOINT=http://localhost:6006
OTEL_EXPORTER_OTLP_ENDPOINT=http://localhost:4317
OTEL_EXPORTER_OTLP_HTTP_ENDPOINT=http://localhost:4318
```

If you use cloud providers on some paths, add the relevant credentials such as `OPENAI_API_KEY`, `ANTHROPIC_API_KEY`, or `COHERE_API_KEY`.

## Start Locally

The simplest local entrypoint is:

```bash
make dev-up
```

That target starts:

- `qdrant`
- `elasticsearch`
- `phoenix`
- `uv run uvicorn apps.api.main:app --reload --host 0.0.0.0 --port 8000`

Useful URLs:

- API docs: `http://localhost:8000/docs`
- Health: `http://localhost:8000/api/v1/health`
- Phoenix UI: `http://localhost:6006`
- Qdrant: `http://localhost:6333`
- Elasticsearch: `http://localhost:9200`

To stop the local services later:

```bash
docker compose stop qdrant elasticsearch phoenix
```

## Query Example

```bash
curl -X POST http://localhost:8000/api/v1/query \
  -H "Content-Type: application/json" \
  -d '{
    "query": "What does the uploaded document say about eligibility?",
    "parameters": {}
  }'
```

## Ingestion Examples

Upload a file:

```bash
curl -X POST http://localhost:8000/api/v1/ingest/upload \
  -F "file=@/absolute/path/to/document.pdf"
```

Ingest raw text:

```bash
curl -X POST http://localhost:8000/api/v1/ingest \
  -H "Content-Type: application/json" \
  -d '{
    "documents": [
      {
        "content": "Your document text goes here",
        "metadata": {"source": "manual"}
      }
    ],
    "parameters": {}
  }'
```

## Development Commands

```bash
make test
make test-unit
make test-integration
make test-e2e
make lint
make format
make typecheck
make docs
```

## Notes

- `make run-api` runs `uvicorn` directly and assumes the current shell already has the right environment.
- `make dev-up` is the easiest default because it starts the local dependencies the current query path relies on.
- `GET /api/v1/query/{query_id}` is currently a minimal status stub, not a persisted job-tracking API.
