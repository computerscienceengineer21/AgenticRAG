# AgenticRAG

AgenticRAG is a FastAPI-based RAG service with:

- agentic query transformation and orchestration
- document ingestion for raw text and uploaded files
- dense and sparse retrieval paths
- Qdrant for vector storage
- Elasticsearch for sparse retrieval
- Arize Phoenix and OpenTelemetry for tracing and metrics

The active runtime is centered around `apps/api/main.py` and the packages under `packages/`.

## Current Repo Layout

```text
AgenticRAG/
├── apps/api/                  # FastAPI app and HTTP routes
├── packages/
│   ├── core/                  # Base abstractions and execution context
│   ├── generation/            # Response generation
│   ├── infrastructure/        # DI container and wiring
│   ├── ingestion/             # Parsing, chunking, embedding, indexing
│   ├── observability/         # Tracing, metrics, evaluation
│   ├── orchestration/         # Planner, orchestrator, runtime state
│   ├── retrieval/             # Query transform, retrieval, reranking
│   └── shared/                # Shared config and types
├── configs/                   # YAML config for query transform and observability
├── scripts/                   # Utility scripts for setup, evaluation, indexing
├── tests/                     # Unit, integration, and e2e tests
├── docker-compose.yml         # Local infra services
└── Makefile                   # Local developer commands
```

## Local Prerequisites

- Python 3.12+
- [uv](https://github.com/astral-sh/uv)
- Docker with `docker compose`
- Optional but recommended: local Ollama at `http://localhost:11434`

The codebase still contains integrations for OpenAI, Anthropic, Cohere, Redis, Celery, Chroma, Milvus, and Postgres, but the main local query path today is API + Qdrant + Elasticsearch + Phoenix, with several LLM defaults pointing at local Ollama.

## Install

```bash
uv venv
uv pip install -e ".[dev,test,docs,lint]"
```

If you use a virtualenv shell workflow, activate `.venv` after creating it. If you use `uv run`, activation is not required.

For a fresh machine or automation setup, use the bootstrap script instead:

```bash
bash scripts/setup.sh
```

That script installs `uv` if needed, creates `.venv`, installs dependencies, creates a default `.env` when missing, starts `qdrant` + `elasticsearch` + `phoenix`, starts the API, and waits for `/api/v1/health`.

## Environment

The app loads environment variables from a project-root `.env` if present. A minimal local example:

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

If you want to use cloud providers for some paths, add the relevant keys such as `OPENAI_API_KEY`, `ANTHROPIC_API_KEY`, or `COHERE_API_KEY`.

## Start Locally

One command now starts the main local dependencies and the API:

```bash
make dev-up
```

That target:

- starts `qdrant`
- starts `elasticsearch`
- starts `phoenix`
- runs `uv run uvicorn apps.api.main:app --reload --host 0.0.0.0 --port 8000`

Useful URLs:

- API docs: [http://localhost:8000/docs](http://localhost:8000/docs)
- Health: [http://localhost:8000/api/v1/health](http://localhost:8000/api/v1/health)
- Phoenix UI: [http://localhost:6006](http://localhost:6006)
- Qdrant: [http://localhost:6333](http://localhost:6333)
- Elasticsearch: [http://localhost:9200](http://localhost:9200)

To stop the local services later:

```bash
docker compose stop qdrant elasticsearch phoenix
```

For CI/CD or non-interactive bootstrap flows:

```bash
bash scripts/setup.sh --ci
```

Useful variants:

- `bash scripts/setup.sh --no-api`
- `bash scripts/setup.sh --prod --no-api`
- `bash scripts/setup.sh --foreground-api`

## API Surface

The active API routes are mounted under `/api/v1`:

- `GET /health`
- `GET /ready`
- `GET /live`
- `POST /query`
- `GET /query/{query_id}`
- `POST /ingest`
- `POST /ingest/upload`
- `GET /ingest/{ingestion_id}`

### Query Example

```bash
curl -X POST http://localhost:8000/api/v1/query \
  -H "Content-Type: application/json" \
  -d '{
    "query": "What does the uploaded document say about eligibility?",
    "parameters": {}
  }'
```

### Upload and Ingest Example

```bash
curl -X POST http://localhost:8000/api/v1/ingest/upload \
  -F "file=@/absolute/path/to/document.pdf"
```

### Raw Document Ingestion Example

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

- `make run-api` uses the current shell environment and assumes dependencies are already available.
- `make dev-up` is the easiest local entrypoint because it uses `uv run` for the API and starts only the services the current local flow depends on.
- The ingestion and query paths keep some fallback behavior, including loading sample corpus data when no uploaded corpus is present.
