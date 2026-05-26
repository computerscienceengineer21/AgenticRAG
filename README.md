# Agentic RAG Platform

Enterprise-grade Agentic Retrieval-Augmented Generation platform built with Python 3.12+, FastAPI, LangChain, and LangGraph.

## Architecture

This platform follows Clean Architecture, Hexagonal Architecture, and Domain-Driven Design principles with a plugin-based modular design.

### Key Features

- 🎯 **Agentic Orchestration**: Intelligent query planning and execution
- 🔌 **Plugin Architecture**: Runtime-extensible components
- 🚀 **Async-First**: Built on asyncio for high performance
- 📊 **Observability**: Integrated tracing, metrics, and logging
- 🧪 **Experiment Framework**: Built-in A/B testing and benchmarking
- 🔄 **Strategy Pattern**: Swappable algorithms for all components
- 🏗️ **Production-Ready**: Type-safe, tested, and scalable

## Project Structure

```
agentic-rag/
├── apps/                    # Application entry points
│   ├── api/                # FastAPI application
│   ├── worker/             # Celery workers
│   ├── scheduler/          # Task scheduling
│   └── experiments/        # Experiment runners
├── packages/               # Core packages
│   ├── core/              # Core abstractions
│   ├── orchestration/     # Orchestration engine
│   ├── agents/            # Agent implementations
│   ├── ingestion/         # Document ingestion
│   ├── retrieval/         # Retrieval strategies
│   ├── reranking/         # Reranking strategies
│   ├── generation/        # Generation strategies
│   ├── evaluation/        # Evaluation framework
│   ├── vectorstores/      # Vector store adapters
│   ├── observability/     # Tracing and metrics
│   ├── planner/           # Query planning
│   ├── memory/            # State management
│   ├── shared/            # Shared utilities
│   └── plugins/           # Plugin system
└── tests/                 # Test suites
```

## Prerequisites

- Python 3.12+
- [uv](https://github.com/astral-sh/uv) package manager
- Docker & Docker Compose (for services)
- PostgreSQL 15+
- Redis 7+

## Installation

### 1. Install uv

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```

### 2. Clone and Setup

```bash
git clone <repository-url>
cd agentic-rag
```

### 3. Create Virtual Environment

```bash
uv venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate
```

### 4. Install Dependencies

```bash
# Install all dependencies
uv pip install -e ".[dev,test,docs]"

# Or install production dependencies only
uv pip install -e .
```

### 5. Setup Environment

```bash
cp .env.example .env
# Edit .env with your configuration
```

### 6. Start Infrastructure Services

```bash
docker-compose up -d
```

### 7. Run Database Migrations

```bash
make migrate
```

## Usage

### Start API Server

```bash
# Development
make run-api

# Production
make run-api-prod
```

### Start Worker

```bash
make run-worker
```

### Run Tests

```bash
# All tests
make test

# Unit tests only
make test-unit

# Integration tests
make test-integration

# With coverage
make test-coverage
```

### Code Quality

```bash
# Format code
make format

# Lint code
make lint

# Type check
make typecheck

# All checks
make check
```

## Development

### Adding a New Strategy

1. Create strategy interface in appropriate package
2. Implement concrete strategy
3. Register in strategy registry
4. Add tests

Example:

```python
from packages.core.strategies import Strategy

class MyCustomStrategy(Strategy):
    async def execute(self, context: Context) -> Result:
        # Implementation
        pass
```

### Creating a Plugin

1. Create plugin directory in `packages/plugins/`
2. Add `plugin.yaml` manifest
3. Implement plugin interface
4. Plugin will be auto-discovered on startup

### Running Experiments

```bash
python -m apps.experiments.runner --config configs/experiments/my_experiment.yaml
```

## Architecture Patterns

### Strategy Pattern
All algorithms (parsing, chunking, retrieval, etc.) use the Strategy pattern for runtime swapping.

### Factory Pattern
Factories create configured instances of strategies and agents.

### Registry Pattern
Central registries manage available strategies, tools, and plugins.

### Dependency Injection
All dependencies are injected via the DI container.

### Observer Pattern
Event-driven architecture for extensibility and monitoring.

## Ingestion Architecture (Single Path)

Document ingestion uses a single authoritative runtime path:

`API -> GlobalOrchestrator.execute_ingestion -> PlannerAgent.build_ingestion_plan -> ParsingAgent -> ChunkingAgent -> EmbeddingAgent`

- Planner/orchestrator owns dynamic strategy reasoning and fallback ordering.
- Parsing/chunking agents are pure executors of planner-assigned strategies.

See: `docs/ingestion-architecture-current.md`

## Observability

### Tracing
Integrated with OpenTelemetry and Arize Phoenix for distributed tracing.

### Metrics
Prometheus-compatible metrics exposed at `/metrics`.

### Logging
Structured logging with correlation IDs.

## API Documentation

Once the API is running, visit:
- Swagger UI: http://localhost:8000/docs
- ReDoc: http://localhost:8000/redoc
- OpenAPI JSON: http://localhost:8000/openapi.json

## Contributing

1. Create feature branch
2. Make changes with tests
3. Run `make check`
4. Submit pull request

## License

[Your License]

## Support

[Your Support Information]
