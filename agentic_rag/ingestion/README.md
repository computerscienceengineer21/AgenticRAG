# Ingestion Pipeline

This module owns document ingestion concerns only.

Execution flow (reusing existing implementation):
1. Parse documents
2. Chunk parsed text
3. Generate embeddings
4. Persist vectors/index artifacts

Primary entrypoint:
- `agentic_rag.ingestion.pipelines.DocumentIngestionPipeline`

Notes:
- This facade delegates to `GlobalOrchestrator.execute_ingestion` (single ingestion path).
- Planner/orchestrator remains the only source of strategy decisions.
