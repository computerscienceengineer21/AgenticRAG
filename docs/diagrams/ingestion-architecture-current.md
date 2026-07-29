# Ingestion Architecture (Current)

This project now uses a single ingestion execution path.

## Authoritative Path

1. API receives ingestion request (`/api/v1/ingest` or `/api/v1/ingest/upload`)
2. `GlobalOrchestrator.execute_ingestion(...)`
3. `PlannerAgent.build_ingestion_plan(...)`
4. Planner performs:
   - document feature detection/classification
   - policy routing
   - parser/chunker strategy chain selection
   - fallback ordering
5. Orchestrator executes plan steps:
   - `ParsingAgent` (pure executor)
   - `ChunkingAgent` (pure executor)
   - `EmbeddingAgent` (pure executor)

## Design Rules

- All dynamic strategy reasoning lives in planner/orchestrator.
- Parser and chunker agents do not self-select or self-route strategies.
- Strategy implementations remain registry-driven and pluggable.
- Decision trace/log origin is planner/orchestrator.

## Observability Signals for Ingestion

For each ingestion request, look for logs such as:
- `ingestion_execution_plan_created`
- `ingestion_parser_attempt`
- `ingestion_parser_selected`
- `ingestion_chunker_attempt`
- `ingestion_chunker_selected`

## Notes

- The old direct ingestion pipeline module was removed to avoid redundant paths.
- `DocumentIngestionPipeline` is now an orchestrator facade for script/API compatibility.
