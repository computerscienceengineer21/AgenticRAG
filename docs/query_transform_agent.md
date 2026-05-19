# QueryTransformAgent — Architecture & Design

## Overview

The `QueryTransformAgent` is a production-grade, configuration-driven query
transformation pipeline for RAG systems.

**What it does:**
- Classifies retrieval intent
- Rewrites and normalises queries
- Decomposes complex multi-hop questions
- Expands semantic meaning (synonyms, acronyms, HyDE)
- Generates keyword and semantic query variants
- Infers metadata filters and temporal constraints
- Extracts named entities and topics
- Selects the optimal retrieval strategy
- Produces a deterministic structured `QueryTransformOutput`

**What it does NOT do:**
- Retrieve documents
- Rerank results
- Generate final answers
- Store embeddings or manage vector DBs

---

## Package Structure

```
packages/retrieval/query_transform/
├── __init__.py              # Public surface
├── agent.py                 # QueryTransformAgent (main class)
├── factory.py               # QueryTransformAgentFactory (wiring)
├── planner.py               # QueryTransformPlanner (execution engine)
├── tool_registry.py         # QueryTransformToolRegistry
├── schemas.py               # All Pydantic models (Input/Output/State/Config)
├── evaluation.py            # Evaluation hook interfaces
├── observability.py         # Tracer, AuditLogger, TokenUsageTracker, Metrics
│
├── llm/
│   ├── base.py              # BaseLLMClient + LLMResponse
│   ├── openai_client.py     # OpenAI implementation
│   ├── anthropic_client.py  # Anthropic implementation
│   └── factory.py           # LLMClientFactory (registry-based)
│
├── prompts/
│   ├── registry.py          # PromptRegistry (versioned, overridable)
│   └── renderer.py          # Jinja2 PromptRenderer
│
└── tools/
    ├── base.py              # BaseTool (abstract, with run() wrapper)
    ├── ambiguity_detection.py
    ├── query_rewrite.py
    ├── keyword_generation.py
    ├── semantic_expansion.py
    ├── synonym_expansion.py
    ├── acronym_expansion.py
    ├── query_expansion.py   # LLM-free merge tool
    ├── decomposition.py
    ├── entity_extraction.py
    ├── temporal_constraint.py
    ├── metadata_inference.py
    ├── hyde.py
    └── retrieval_strategy.py
```

---

## Sequence Diagram — Full Pipeline Execution

```
Caller                  QueryTransformAgent         QueryTransformPlanner
  │                            │                             │
  │  transform(input)          │                             │
  │──────────────────────────► │                             │
  │                            │  _execute_internal()        │
  │                            │  init QueryTransformState   │
  │                            │                             │
  │                            │  planner.execute(state)     │
  │                            │────────────────────────────►│
  │                            │                             │
  │                            │                             │  resolve_ordered(tools)
  │                            │                             │──────────────────────►
  │                            │                             │  [(tool, config), ...]
  │                            │                             │◄──────────────────────
  │                            │                             │
  │                            │                             │  for each (tool, cfg):
  │                            │                             │
  │                            │                             │  check_dependencies()
  │                            │                             │──────────────────────►
  │                            │                             │  ok / skip
  │                            │                             │◄──────────────────────
  │                            │                             │
  │                            │                             │  tool.run(state, cfg)
  │                            │                             │──────────────────────►
  │                            │                             │
  │                            │                             │  BaseTool.run():
  │                            │                             │    start timer
  │                            │                             │    tool.execute(state, cfg)
  │                            │                             │      llm.complete_structured()
  │                            │                             │      mutate state
  │                            │                             │      record_transformation()
  │                            │                             │    stop timer
  │                            │                             │    return ToolResult
  │                            │                             │◄──────────────────────
  │                            │                             │
  │                            │                             │  (repeat for all tools)
  │                            │                             │
  │                            │  [tool_results]             │
  │                            │◄────────────────────────────│
  │                            │                             │
  │                            │  _assemble_output(state)    │
  │                            │  emit metrics               │
  │                            │                             │
  │  QueryTransformOutput      │                             │
  │◄───────────────────────────│                             │
```

---

## Data Flow

```
QueryTransformInput
        │
        ▼
QueryTransformState (initialised)
        │
        ▼
┌─────────────────────────────────────────────────────────┐
│                  Tool Pipeline (ordered)                 │
│                                                         │
│  [10] AmbiguityDetectionTool  ──► state.ambiguity_score │
│  [20] AcronymExpansionTool    ──► state.working_query   │
│  [30] EntityExtractionTool    ──► state.extracted_entities│
│  [40] TemporalConstraintTool  ──► state.temporal_constraint│
│  [50] QueryRewriteTool        ──► state.rewritten_queries│
│  [60] KeywordGenerationTool   ──► state.keyword_queries  │
│  [70] SemanticExpansionTool   ──► state.semantic_queries │
│  [80] SynonymExpansionTool    ──► state.expanded_terms   │
│  [90] QueryExpansionTool      ──► state.rewritten_queries│
│ [100] DecompositionTool       ──► state.decomposed_queries│
│ [110] MetadataInferenceTool   ──► state.metadata_filters │
│ [120] HyDETool                ──► state.hypothetical_doc │
│ [130] RetrievalStrategyTool   ──► state.retrieval_strategy│
│                                                         │
└─────────────────────────────────────────────────────────┘
        │
        ▼
QueryTransformOutput (assembled from final state)
        │
        ▼
Downstream Retrievers
```

---

## Design Patterns

| Pattern | Where Used |
|---------|-----------|
| **Strategy** | Each tool is a swappable strategy |
| **Registry** | `QueryTransformToolRegistry`, `LLMClientFactory`, `PromptRegistry` |
| **Factory** | `QueryTransformAgentFactory`, `LLMClientFactory` |
| **Template Method** | `BaseTool.run()` wraps `execute()` |
| **Chain of Responsibility** | Planner executes tools in sequence |
| **Dependency Injection** | All dependencies injected via constructor |
| **Observer** | `AuditLogger`, `QueryTransformTracer` |
| **Builder** | `QueryTransformAgentFactory.create()` |

---

## Configuration-Driven Behaviour

All behaviour is controlled by `QueryTransformConfig` (loaded from YAML):

```yaml
# Enable/disable individual tools
tools:
  - name: hyde
    enabled: false   # disable HyDE for this deployment

# Control generation limits
max_rewritten_queries: 3
max_keyword_queries: 2

# Inject domain knowledge
domain_context: "enterprise software documentation"
ontology_terms: ["RAG", "LLM", "vector store", "embedding"]

# Override any prompt
prompt_overrides:
  query_rewrite: "Custom rewrite prompt for {{ query }}"

# Switch LLM provider
llm:
  provider: anthropic
  model: claude-3-haiku-20240307
```

Two pre-built configs are provided:
- `configs/query_transform_default.yaml` — full pipeline, all tools
- `configs/query_transform_fast.yaml` — minimal pipeline for low latency

---

## Extending the System

### Adding a New Tool

1. Create `packages/retrieval/query_transform/tools/my_tool.py`:

```python
from packages.retrieval.query_transform.tools.base import BaseTool

class MyTool(BaseTool):
    name = "my_tool"
    description = "Does something useful."

    async def execute(self, state, config) -> ToolResult:
        # mutate state
        state.record_transformation(self.name, "description", "before", "after")
        return ToolResult(tool_name=self.name, success=True)
```

2. Register in `QueryTransformAgentFactory.create()`:

```python
all_tools.append(MyTool(...))
```

3. Enable in YAML config:

```yaml
tools:
  - name: my_tool
    enabled: true
    order: 95
```

No other source changes needed.

### Adding a New LLM Provider

```python
from packages.retrieval.query_transform.llm.factory import LLMClientFactory

class MyLLMClient(BaseLLMClient):
    async def complete(self, prompt, system_prompt=None, **kwargs):
        # call your provider
        return LLMResponse(content="...", tokens_used=10)

LLMClientFactory.register("my_provider", MyLLMClient)
```

Then set `llm.provider: my_provider` in YAML.

### Adding a New Prompt

```python
registry.register("my_prompt", "Analyse {{ query }} for {{ purpose }}")
```

Or override at runtime via `QueryTransformConfig.prompt_overrides`.

---

## Observability

### Structured Logs

Every tool emits structured log events:
- `tool_started` — tool name, request_id
- `tool_succeeded` — latency_ms, tokens_used
- `tool_failed_gracefully` — error message
- `query_transform_request_summary` — full pipeline summary

### Metrics

| Metric | Type | Description |
|--------|------|-------------|
| `query_transform.executions_total` | Counter | Total pipeline executions |
| `query_transform.pipeline_latency_ms` | Histogram | End-to-end latency |
| `query_transform.tool_latency_ms` | Histogram | Per-tool latency |
| `query_transform.tokens_used` | Gauge | LLM tokens per request |
| `query_transform.confidence_score` | Gauge | Output confidence |
| `query_transform.tool_failures_total` | Counter | Tool failure count |

### Audit Trail

Every transformation is recorded in `state.transformations`:

```json
{
  "tool": "query_rewrite",
  "description": "Normalized working query",
  "before": "what is rag",
  "after": "What is retrieval-augmented generation (RAG)?",
  "extra": {"rewrites": ["Explain RAG", "How does RAG work?"]}
}
```

---

## Testing Strategy

```
tests/
├── unit/retrieval/query_transform/
│   ├── conftest.py          # MockLLMClient, fixtures
│   ├── test_schemas.py      # Schema validation, constraints
│   ├── test_tools.py        # Each tool in isolation
│   ├── test_tool_registry.py# Registry operations
│   ├── test_planner.py      # Dependency resolution, ordering
│   ├── test_agent.py        # Agent output assembly, metrics
│   └── test_prompts.py      # Registry + renderer
│
└── integration/
    └── test_query_transform_pipeline.py  # Full pipeline, scripted LLM
```

Run unit tests only:
```bash
pytest tests/unit/retrieval/query_transform/ -v
```

Run integration tests:
```bash
pytest -m integration tests/integration/test_query_transform_pipeline.py -v
```

---

## Production Considerations

1. **LLM Costs** — Use `TokenUsageTracker` to monitor per-request costs.
   Set `max_tokens` conservatively in `LLMProviderConfig`.

2. **Latency** — Use `query_transform_fast.yaml` for latency-sensitive paths.
   Disable HyDE, decomposition, and strategy selection for simple queries.

3. **Reliability** — `BaseTool.run()` catches all exceptions.
   A failing tool never aborts the pipeline (graceful degradation).
   `complete_structured()` retries up to `max_retries` on parse failures.

4. **Prompt Versioning** — Use `prompt_version` in config to manage
   prompt migrations without code changes.

5. **Multi-tenancy** — Pass `user_context` and `system_constraints` in
   `QueryTransformInput` to customise behaviour per tenant.

6. **Caching** — The output is deterministic for the same input + config.
   Cache `QueryTransformOutput` by `(user_query, config_hash)` to avoid
   redundant LLM calls for repeated queries.
