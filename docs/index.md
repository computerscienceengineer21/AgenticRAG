# Agentic RAG Platform

Welcome to the Agentic RAG Platform documentation!

## What is Agentic RAG?

The Agentic RAG Platform is an enterprise-grade system for building intelligent Retrieval-Augmented Generation (RAG) applications. It combines the power of large language models with intelligent document retrieval to provide accurate, contextual responses.

## Key Features

### 🎯 Intelligent Orchestration
- Adaptive query planning
- Dynamic pipeline selection
- Optimized execution strategies

### 🔌 Plugin Architecture
- Runtime-extensible components
- Custom strategy implementations
- Easy integration of new models

### 🚀 Production-Ready
- Type-safe codebase
- Comprehensive testing
- Observability built-in
- Scalable architecture

### 📊 Experiment Framework
- A/B testing support
- Performance benchmarking
- Reproducible experiments

### 🔄 Multiple Strategies
- **Parsing**: PyPDF, Unstructured, OCR, Tika
- **Chunking**: Fixed, Semantic, Hierarchical, Agentic
- **Embedding**: OpenAI, BGE, Qwen, Nomic
- **Retrieval**: Dense, Sparse, Hybrid, Graph, ColBERT
- **Reranking**: Cross-Encoder, LLM, ColBERT, FlashRank
- **Generation**: Standard, Structured, Citation
- **Evaluation**: RAGAS, Hallucination Detection, Human

## Quick Start

### Installation

```bash
# Install uv
curl -LsSf https://astral.sh/uv/install.sh | sh

# Clone repository
git clone <repository-url>
cd agentic-rag

# Run setup script
./scripts/setup.sh
```

### Basic Usage

```python
from packages.orchestration import GlobalOrchestrator
from packages.shared.types import Query

# Create query
query = Query(id="1", text="What is machine learning?")

# Execute query
result = await orchestrator.execute_query(query)

print(result.data)
```

### API Usage

```bash
# Start API server
make run-api

# Query endpoint
curl -X POST http://localhost:8000/api/v1/query \
  -H "Content-Type: application/json" \
  -d '{"query": "What is machine learning?"}'
```

## Architecture

The platform follows Clean Architecture, Hexagonal Architecture, and Domain-Driven Design principles:

- **Core Layer**: Domain entities and business logic
- **Application Layer**: Use cases and orchestration
- **Infrastructure Layer**: External integrations
- **Presentation Layer**: API and interfaces

See [Architecture Documentation](architecture/overview.md) for details.

## Components

### Global Orchestrator
Central coordinator for all agent executions.

### Planner Agent
Intelligent execution planning and optimization.

### Decision Engine
Policy-based routing and strategy selection.

### Agents
- **Parsing Agent**: Document parsing
- **Chunking Agent**: Document chunking
- **Embedding Agent**: Embedding generation
- **Retrieval Agent**: Document retrieval
- **Reranking Agent**: Result reranking
- **Generation Agent**: Response generation
- **Evaluation Agent**: Response evaluation

## Use Cases

### Document Q&A
Build intelligent question-answering systems over your documents.

### Knowledge Base Search
Create powerful search experiences with semantic understanding.

### Content Generation
Generate contextual content based on retrieved information.

### Research Assistant
Build AI assistants that can reason over large document collections.

## Next Steps

- [Ingestion Architecture (Current)](ingestion-architecture-current.md)
- [Installation Guide](getting-started/installation.md)
- [Quick Start Tutorial](getting-started/quickstart.md)
- [Architecture Overview](architecture/overview.md)
- [API Reference](api/rest.md)
- [Creating Plugins](plugins/creating.md)
- [Delivery Tracker](tracker.md)

## Community

- **GitHub**: [Repository Link]
- **Discord**: [Discord Link]
- **Documentation**: [Docs Link]

## License

[Your License]
