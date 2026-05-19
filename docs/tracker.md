# Delivery Tracker

This document tracks the major open TODOs across the current Agentic RAG scaffold so the team can stay aligned while working in parallel.

## Status Legend

- `Done`: Implemented and wired at the current scaffold level
- `In Progress`: Partially implemented or stubbed
- `Todo`: Not implemented yet

## Generation

| Area | Status | Notes |
|---|---|---|
| `StandardGeneration` strategy scaffold | `Done` | Implemented with shared helpers and a stubbed LLM call in `packages/generation/strategies/generation.py`. |
| `CitationGeneration` strategy scaffold | `Done` | Implemented with citation extraction and a stubbed LLM call. |
| `StructuredGeneration` strategy scaffold | `Done` | Implemented with structured-output prompting and a stubbed LLM call. |
| Shared generation helpers | `Done` | Query validation, context normalization, bounded context formatting, and no-context fallback are shared. |
| Real LLM integration for generation strategies | `Todo` | Replace stubbed `_generate_with_llm(...)` methods with actual model client calls. |
| Generation confidence scoring | `Todo` | Extend structured/citation outputs and result models with confidence handling. |
| Missing-information handling | `In Progress` | Structured stub includes a field, but there is no first-class DTO support yet. |
| Refusal behavior for insufficient evidence | `Todo` | Prompts mention insufficiency, but there is no explicit refusal policy or validator. |

## Evaluation

| Area | Status | Notes |
|---|---|---|
| `EvaluationAgent` scaffold | `Done` | Agent shell exists and can resolve evaluation strategies once registered. |
| Evaluation strategy registration | `Todo` | `scripts/register_strategies.py` still needs evaluation strategy registration. |
| Concrete evaluation strategies | `Todo` | RAGAS, hallucination, and human evaluation strategy implementations are still missing. |

## Query API

| Area | Status | Notes |
|---|---|---|
| Return actual generation output from `/query` | `Done` | `apps/api/routes/query.py` now returns `GenerationResult.text`, `citations`, and merged metadata. |
| Query status endpoint | `Todo` | `/query/{query_id}` still returns a placeholder status response. |

## Orchestration

| Area | Status | Notes |
|---|---|---|
| Agent registration in orchestrator | `Done` | The DI container now registers agents with the orchestrator at startup. |
| Dependency propagation into generation | `Done` | Downstream steps can now consume upstream results; generation receives reranked chunks as `context`. |
| Parallel execution for independent steps | `Todo` | The orchestrator still runs ready steps sequentially. |
| Retry and error recovery | `Todo` | Execution failures are not retried. |
| Streaming responses | `Todo` | No streaming generation path yet. |
| Workflow management | `Todo` | `coordinate_agents` and broader workflow management still need implementation follow-through. |

## Planning And Routing

| Area | Status | Notes |
|---|---|---|
| Decision-tree evaluation | `Todo` | `packages/orchestration/decision_engine.py` still returns default decisions. |
| Generation strategy selection by query type | `Todo` | Planner currently uses a fixed generation strategy instead of intent-based routing. |
| Dynamic chunk-count selection | `Todo` | Retrieval depth is still hardcoded. |
| Context-quality routing | `Todo` | No policy yet for compressing, trimming, or reordering context before generation. |
| Cost and latency estimation | `Todo` | Planner methods still use placeholders. |

## Retrieval And Reranking Dependencies

| Area | Status | Notes |
|---|---|---|
| Retrieval strategy registration | `Todo` | Still not registered in `scripts/register_strategies.py`. |
| Reranking strategy registration | `Todo` | Still not registered in `scripts/register_strategies.py`. |
| Retrieval strategy implementations | `Todo` | Needed for the generation pipeline to produce real context. |
| Reranking strategy implementations | `Todo` | Needed for real evidence ordering before generation. |

## Notes For Parallel Work

- Generation strategy work is currently isolated in `packages/generation/strategies/generation.py`.
- API response wiring is now aligned with `GenerationResult`.
- Retrieval, reranking, evaluation, and decision-engine work can continue independently as long as they preserve the current DTO contracts.
