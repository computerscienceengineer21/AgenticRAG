# Query Pipeline

This module owns user-query-time concerns only.

Execution flow (reusing existing implementation):
1. Query transformation
2. Retrieval
3. Reranking
4. Orchestration and response synthesis

Primary entrypoint:
- `agentic_rag.query.pipelines.UserQueryPipeline`

Bootstrap helper:
- `agentic_rag.query.pipelines.bootstrap_query_retrieval`

Notes:
- This module delegates to existing orchestration/retrieval code under `packages/`.
- Runtime behavior is preserved by using the same orchestrator and DI container.
