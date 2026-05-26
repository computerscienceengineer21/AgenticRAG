# Quick Start Guide - Agentic RAG Platform

Get up and running with the Agentic RAG platform in 5 minutes!

## Prerequisites

- Python 3.12 or higher
- [uv](https://github.com/astral-sh/uv) package manager
- Docker and Docker Compose
- Git

## Installation

### 1. Install uv (if not already installed)

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```

### 2. Clone the Repository

```bash
git clone <your-repo-url>
cd AgenticRAG
```

### 3. Run Setup Script

```bash
chmod +x scripts/setup.sh
./scripts/setup.sh
```

This will:
- Create a virtual environment
- Install all dependencies
- Copy `.env.example` to `.env`
- Start infrastructure services (PostgreSQL, Redis, Vector DBs)

### 4. Configure Environment

Edit `.env` file with your API keys:

```bash
# Required for OpenAI embeddings and LLM
OPENAI_API_KEY=your-key-here

# Optional: Other providers
ANTHROPIC_API_KEY=your-key-here
COHERE_API_KEY=your-key-here
```

## Running the Platform

### Start the API Server

```bash
# Development mode (with auto-reload)
make run-api

# Or manually
uvicorn apps.api.main:app --reload --host 0.0.0.0 --port 8000
```

The API will be available at:
- **API**: http://localhost:8000
- **Swagger UI**: http://localhost:8000/docs
- **ReDoc**: http://localhost:8000/redoc

### Verify Installation

```bash
# Check health
curl http://localhost:8000/api/v1/health

# Expected response:
# {"status":"healthy","version":"0.1.0"}
```

## Your First Query

### Using curl

```bash
curl -X POST http://localhost:8000/api/v1/query \
  -H "Content-Type: application/json" \
  -d '{
    "query": "What is machine learning?",
    "parameters": {}
  }'
```

### Using Python

```python
import httpx
import asyncio

async def query_rag():
    async with httpx.AsyncClient() as client:
        response = await client.post(
            "http://localhost:8000/api/v1/query",
            json={
                "query": "What is machine learning?",
                "parameters": {}
            }
        )
        print(response.json())

asyncio.run(query_rag())
```

### Using the Python SDK (Direct)

```python
import asyncio
from packages.orchestration import GlobalOrchestrator
from packages.shared.types import Query
from packages.infrastructure.di_container import get_injector

async def main():
    # Get orchestrator from DI container
    injector = get_injector()
    orchestrator = injector.get(GlobalOrchestrator)
    
    # Create query
    query = Query(
        id="1",
        text="What is machine learning?"
    )
    
    # Execute query
    result = await orchestrator.execute_query(query)
    
    print(f"Success: {result.success}")
    print(f"Data: {result.data}")

asyncio.run(main())
```

## Ingesting Documents

### Upload Files

```bash
curl -X POST http://localhost:8000/api/v1/ingest/upload \
  -F "files=@document1.pdf" \
  -F "files=@document2.pdf"
```

### Ingest JSON Documents

```bash
curl -X POST http://localhost:8000/api/v1/ingest \
  -H "Content-Type: application/json" \
  -d '{
    "documents": [
      {
        "content": "Machine learning is a subset of AI...",
        "metadata": {"source": "textbook", "chapter": 1}
      }
    ],
    "parameters": {
      "chunking_strategy": "semantic",
      "embedding_strategy": "openai"
    }
  }'
```

## Development Commands

```bash
# Run all tests
make test

# Run specific test types
make test-unit
make test-integration
make test-e2e

# Code quality checks
make lint          # Run linter
make format        # Format code
make typecheck     # Run type checker
make check         # Run all checks

# Documentation
make docs          # Build documentation

# Clean up
make clean         # Remove temporary files
```

## Project Structure Overview

```
AgenticRAG/
├── apps/api/              # FastAPI application
├── packages/
│   ├── core/             # Core abstractions
│   ├── orchestration/    # Orchestration engine
│   ├── ingestion/        # Document ingestion
│   ├── retrieval/        # Document retrieval
│   ├── generation/       # Response generation
│   ├── infrastructure/   # DI container, config
│   └── plugins/          # Plugin system
├── tests/                # Test suites
├── configs/              # Configuration files
└── docs/                 # Documentation
```

## Key Concepts

### Agents
Agents are autonomous components that perform specific tasks:
- **ParsingAgent**: Parse documents
- **ChunkingAgent**: Split documents into chunks
- **EmbeddingAgent**: Generate embeddings
- **RetrievalAgent**: Retrieve relevant documents
- **GenerationAgent**: Generate responses

### Strategies
Strategies are swappable algorithms:
- **Parsing**: PyPDF, Unstructured, OCR, Tika
- **Chunking**: Fixed, Semantic, Hierarchical, Agentic
- **Embedding**: OpenAI, BGE, Qwen, Nomic
- **Retrieval**: Dense, Sparse, Hybrid, Graph

### Orchestrator
The GlobalOrchestrator coordinates all agents and manages workflow execution.

## Configuration

### Environment Variables

Key environment variables in `.env`:

```bash
# Application
APP_ENV=development
LOG_LEVEL=INFO

# Database
DATABASE_URL=postgresql+asyncpg://user:password@localhost:5432/agentic_rag

# Redis
REDIS_URL=redis://localhost:6379/0

# Vector Stores
CHROMA_HOST=localhost
CHROMA_PORT=8001

# LLM Providers
OPENAI_API_KEY=your-key
ANTHROPIC_API_KEY=your-key

# Observability
ENABLE_TRACING=true
ENABLE_METRICS=true
PHOENIX_COLLECTOR_ENDPOINT=http://localhost:6006
OTEL_EXPORTER_OTLP_ENDPOINT=http://localhost:4317
OTEL_EXPORTER_OTLP_HTTP_ENDPOINT=http://localhost:4318
```

### Start Arize Phoenix

```bash
# Start Phoenix only (Docker)
make run-phoenix

# Tail logs (optional)
make run-phoenix-logs
```

Phoenix endpoints used by this project:
- UI: `http://localhost:6006`
- OTLP gRPC traces: `http://localhost:4317`
- OTLP HTTP traces: `http://localhost:4318`

### YAML Configuration

See `configs/example_config.yaml` for comprehensive configuration options.

## Troubleshooting

### Services Not Starting

```bash
# Check Docker services
docker-compose ps

# View logs
docker-compose logs

# Restart services
docker-compose restart
```

### Import Errors

```bash
# Ensure virtual environment is activated
source .venv/bin/activate

# Reinstall dependencies
uv pip install -e ".[dev,test]"
```

### API Not Responding

```bash
# Check if API is running
curl http://localhost:8000/api/v1/health

# Check logs
# (API logs will be in terminal where you ran make run-api)
```

## Next Steps

### Learn More
1. Read [ARCHITECTURE.md](ARCHITECTURE.md) for design details
2. Check [PROJECT_STRUCTURE.md](PROJECT_STRUCTURE.md) for complete structure
3. Review [CONTRIBUTING.md](CONTRIBUTING.md) for development guidelines

### Extend the Platform
1. **Add Custom Strategies**: Implement new parsing, chunking, or retrieval strategies
2. **Create Plugins**: Build plugins for custom functionality
3. **Integrate Models**: Add support for new LLMs or embedding models

### Example: Adding a Custom Strategy

```python
from packages.core.strategies.base import Strategy
from packages.core.context import ExecutionContext

class MyCustomChunking(Strategy):
    def __init__(self, config):
        super().__init__(name="my_custom", config=config)
    
    async def execute(self, input_data, context: ExecutionContext):
        # Your chunking logic here
        chunks = []
        # ... process input_data ...
        return chunks

# Register the strategy
registry.register_strategy("chunking", "my_custom", MyCustomChunking)
```

## Getting Help

- **Documentation**: Check `docs/` directory
- **Examples**: See `tests/` for usage examples
- **Issues**: Open GitHub issues for bugs
- **Discussions**: Use GitHub discussions for questions

## Common Tasks

### Add a New Endpoint

1. Create route in `apps/api/routes/`
2. Define request/response models
3. Implement endpoint logic
4. Register router in `apps/api/main.py`

### Add a New Agent

1. Extend `BaseAgent` in `packages/`
2. Implement `_execute_internal()`
3. Define capabilities
4. Register in DI container

### Run Experiments

```python
# Create experiment configuration
# Run experiment
# Analyze results
```

## Production Deployment

### Docker

```bash
# Build image
docker build -t agentic-rag:latest .

# Run container
docker run -p 8000:8000 agentic-rag:latest
```

### Kubernetes

```bash
# Apply manifests (to be added)
kubectl apply -f deployments/k8s/
```

## Performance Tips

1. **Use Async**: All I/O operations are async
2. **Batch Operations**: Batch embeddings and retrievals
3. **Cache Results**: Enable caching for repeated queries
4. **Scale Horizontally**: Run multiple API instances
5. **Optimize Strategies**: Choose appropriate strategies for your use case

## Security Checklist

- [ ] Change `SECRET_KEY` in production
- [ ] Use strong database passwords
- [ ] Enable authentication
- [ ] Configure CORS properly
- [ ] Use HTTPS in production
- [ ] Rotate API keys regularly
- [ ] Enable rate limiting

## Monitoring

### Metrics

Access Prometheus metrics at:
```
http://localhost:9090/metrics
```

### Tracing

View traces in Arize Phoenix:
```
http://localhost:6006
```

### Logs

Structured logs are output to stdout. Configure log aggregation in production.

## Resources

- **Documentation**: http://localhost:8000/docs
- **GitHub**: [Repository URL]
- **Discord**: [Discord Link]
- **Blog**: [Blog URL]

---

**You're all set!** Start building your Agentic RAG application. 🚀
