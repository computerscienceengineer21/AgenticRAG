"""
Pydantic v2 schemas for the QueryTransformAgent.

All public contracts live here:
  - QueryTransformInput   — what callers send in
  - QueryTransformOutput  — what the agent returns
  - QueryTransformState   — mutable working state shared across tools
  - QueryTransformConfig  — configuration-driven behaviour
  - Supporting value objects (Message, TemporalConstraint, …)

Design rules:
  - No business logic in this file.
  - All fields have explicit types and docstrings.
  - Extra fields are forbidden (model_config = ConfigDict(extra="forbid"))
    on input/output; allowed on state so tools can attach arbitrary data.
"""

from __future__ import annotations

from datetime import datetime
from enum import Enum
from typing import Annotated, Any, Dict, List, Optional
from uuid import UUID, uuid4

from pydantic import BaseModel, ConfigDict, Field


# ---------------------------------------------------------------------------
# Enumerations
# ---------------------------------------------------------------------------


class RetrievalIntent(str, Enum):
    """High-level classification of what the user wants to retrieve."""

    FACTUAL = "factual"           # Specific fact lookup
    CONCEPTUAL = "conceptual"     # Explanation / definition
    PROCEDURAL = "procedural"     # How-to / step-by-step
    COMPARATIVE = "comparative"   # Compare A vs B
    TEMPORAL = "temporal"         # Time-bounded information
    NAVIGATIONAL = "navigational" # Find a specific document / resource
    ANALYTICAL = "analytical"     # Aggregate / summarise across sources
    UNKNOWN = "unknown"           # Could not classify


class RetrievalStrategy(str, Enum):
    """Retrieval strategy hint for downstream retrievers."""

    KEYWORD = "keyword"
    SEMANTIC = "semantic"
    HYBRID = "hybrid"
    GRAPH = "graph"
    METADATA_FIRST = "metadata_first"
    HIERARCHICAL = "hierarchical"
    PARENT_CHILD = "parent_child"
    MULTI_HOP = "multi_hop"
    RECURSIVE_DECOMPOSITION = "recursive_decomposition"


class AnswerType(str, Enum):
    """Expected shape of the answer."""

    SHORT_FACT = "short_fact"
    LONG_EXPLANATION = "long_explanation"
    LIST = "list"
    TABLE = "table"
    CODE = "code"
    COMPARISON = "comparison"
    UNKNOWN = "unknown"


class PlanStepKind(str, Enum):
    """What a single step of a retrieval plan does."""

    RETRIEVE = "retrieve"        # Search the corpus for a sub-question
    TABLE_QUERY = "table_query"  # Compute over a queryable table with SQL
    DERIVE = "derive"            # Combine figures already gathered


class PlanApproach(str, Enum):
    """How much machinery a query is judged to need.

    Chosen by the planner from real evidence rather than from the query's wording,
    and mapped to a hop budget by whoever executes the plan.
    """

    SINGLE_PASS = "single_pass"  # One retrieval; today's pipeline
    TABLE_FIRST = "table_first"  # The answer is a computation over a table
    MULTI_STEP = "multi_step"    # A few dependent lookups
    DEEP = "deep"                # Full research loop with reflection


class PresentationLayout(str, Enum):
    """The shape an answer should take when prose alone undersells it."""

    PROSE = "prose"
    KPI_ROW = "kpi_row"
    COMPARISON = "comparison"
    TREND = "trend"
    BREAKDOWN = "breakdown"
    TIMELINE = "timeline"


# ---------------------------------------------------------------------------
# Supporting value objects
# ---------------------------------------------------------------------------


class Message(BaseModel):
    """A single turn in a conversation."""

    model_config = ConfigDict(extra="forbid")

    role: Annotated[str, Field(description="'user' | 'assistant' | 'system'")]
    content: Annotated[str, Field(description="Message text")]
    timestamp: Annotated[
        Optional[datetime],
        Field(default=None, description="When the message was sent"),
    ]


class TemporalConstraint(BaseModel):
    """Inferred time-range constraint for retrieval filtering."""

    model_config = ConfigDict(extra="forbid")

    after: Annotated[
        Optional[datetime],
        Field(default=None, description="Documents must be newer than this"),
    ]
    before: Annotated[
        Optional[datetime],
        Field(default=None, description="Documents must be older than this"),
    ]
    relative_expression: Annotated[
        Optional[str],
        Field(default=None, description="Human-readable expression, e.g. 'last 6 months'"),
    ]


class RetrieverHints(BaseModel):
    """
    Structured hints passed to downstream retrievers.

    Retrievers are free to ignore hints they do not support.
    """

    model_config = ConfigDict(extra="allow")  # allow retriever-specific keys

    top_k: Annotated[int, Field(default=10, ge=1, le=200)]
    min_score: Annotated[float, Field(default=0.0, ge=0.0, le=1.0)]
    use_mmr: Annotated[bool, Field(default=False, description="Maximal Marginal Relevance")]
    fetch_parent_chunks: Annotated[bool, Field(default=False)]
    expand_acronyms: Annotated[bool, Field(default=False)]
    preferred_document_types: Annotated[List[str], Field(default_factory=list)]
    preferred_sources: Annotated[List[str], Field(default_factory=list)]
    extra: Annotated[Dict[str, Any], Field(default_factory=dict)]


class RetrievalPlanStep(BaseModel):
    """One executable step of a retrieval plan.

    A step says what to *find*, never what the answer is. ``table_id`` must name a
    table the planner was actually shown; an invented id is rejected upstream rather
    than passed to a SQL prompt that would then hallucinate a schema for it.
    """

    model_config = ConfigDict(extra="allow")

    id: Annotated[str, Field(description="Short identifier other steps can depend on")]
    kind: PlanStepKind = PlanStepKind.RETRIEVE
    question: Annotated[
        str,
        Field(description="Self-contained question, answerable from the corpus"),
    ]
    reason: Annotated[str, Field(default="", description="Why this step is needed")]
    depends_on: Annotated[
        List[str],
        Field(
            default_factory=list,
            description="Step ids whose results this step needs — how multi-degree "
            "querying is expressed",
        ),
    ]

    # Retrieval tuning; None means "use the pipeline default".
    strategy: Optional[RetrievalStrategy] = None
    top_k: Optional[int] = Field(default=None, ge=1, le=200)
    metadata_filters: Dict[str, Any] = Field(default_factory=dict)

    # Table steps only.
    table_id: Optional[str] = Field(
        default=None,
        description="Id of a table from the evidence digest, never invented",
    )
    table_intent: Optional[str] = Field(
        default=None,
        description="What to compute over the table — not the SQL, and not the result",
    )


class PresentationIntent(BaseModel):
    """Whether this answer deserves more than a paragraph, decided before retrieval.

    Deciding here rather than after generation is what lets the plan gather the data
    a visual needs — a trend chart is only possible if something went looking for the
    series in the first place.
    """

    model_config = ConfigDict(extra="allow")

    eligible: bool = False
    layout: PresentationLayout = PresentationLayout.PROSE
    requested_blocks: Annotated[
        List[str],
        Field(default_factory=list, description="Block kinds worth attempting"),
    ]
    rationale: str = ""


class RetrievalPlan(BaseModel):
    """The executable plan a grounded planner produces.

    Defaults describe today's behaviour exactly: one pass, no presentation. A failed
    or absent planning call therefore degrades to the existing pipeline rather than
    to something new and untested.
    """

    model_config = ConfigDict(extra="allow")

    approach: PlanApproach = PlanApproach.SINGLE_PASS
    steps: List[RetrievalPlanStep] = Field(default_factory=list)
    max_hops: int = Field(default=1, ge=1, le=10)
    stop_conditions: List[str] = Field(default_factory=list)
    answer_contract: Annotated[
        str,
        Field(default="", description="What the finished answer must contain"),
    ]
    presentation: PresentationIntent = Field(default_factory=PresentationIntent)
    reasoning: str = ""

    def table_steps(self) -> List[RetrievalPlanStep]:
        return [step for step in self.steps if step.kind is PlanStepKind.TABLE_QUERY]


# ---------------------------------------------------------------------------
# Agent Input
# ---------------------------------------------------------------------------


class QueryTransformInput(BaseModel):
    """
    Structured input to the QueryTransformAgent.

    Callers must provide at minimum ``user_query``.
    All other fields are optional and enrich the transformation.
    """

    model_config = ConfigDict(extra="forbid")

    user_query: Annotated[
        str,
        Field(min_length=1, description="Raw query text from the user"),
    ]
    conversation_history: Annotated[
        List[Message],
        Field(
            default_factory=list,
            description="Prior conversation turns for context-aware rewriting",
        ),
    ]
    user_context: Annotated[
        Optional[Dict[str, Any]],
        Field(
            default=None,
            description="Caller-supplied user profile / preferences (role, domain, etc.)",
        ),
    ]
    retrieval_context: Annotated[
        Optional[Dict[str, Any]],
        Field(
            default=None,
            description="Hints about the retrieval corpus (available indexes, doc types, etc.)",
        ),
    ]
    system_constraints: Annotated[
        Optional[Dict[str, Any]],
        Field(
            default=None,
            description="Hard constraints: max queries, allowed strategies, latency budget, etc.",
        ),
    ]
    request_id: Annotated[
        UUID,
        Field(default_factory=uuid4, description="Idempotency / tracing key"),
    ]


# ---------------------------------------------------------------------------
# Agent Output
# ---------------------------------------------------------------------------


class QueryTransformOutput(BaseModel):
    """
    Structured output from the QueryTransformAgent.

    This is the retrieval plan consumed by downstream retrievers.
    The agent does NOT retrieve documents — it only prepares instructions.
    """

    model_config = ConfigDict(extra="allow")  # allow future fields without breaking callers

    # ---- Core query representations ----------------------------------------
    normalized_query: Annotated[
        str,
        Field(description="Cleaned, de-ambiguated version of the original query"),
    ]
    rewritten_queries: Annotated[
        List[str],
        Field(default_factory=list, description="Semantically equivalent rewrites"),
    ]
    keyword_queries: Annotated[
        List[str],
        Field(default_factory=list, description="BM25-style keyword queries"),
    ]
    semantic_queries: Annotated[
        List[str],
        Field(default_factory=list, description="Dense-retrieval-optimised queries"),
    ]
    decomposed_queries: Annotated[
        List[str],
        Field(default_factory=list, description="Sub-queries for complex / multi-hop questions"),
    ]
    hypothetical_document: Annotated[
        Optional[str],
        Field(default=None, description="HyDE: a hypothetical answer document for embedding"),
    ]

    # ---- Metadata filters ---------------------------------------------------
    metadata_filters: Annotated[
        Dict[str, Any],
        Field(default_factory=dict, description="Key-value filters for vector store metadata"),
    ]
    temporal_constraint: Annotated[
        Optional[TemporalConstraint],
        Field(default=None, description="Inferred time-range filter"),
    ]

    # ---- Semantic enrichment ------------------------------------------------
    inferred_entities: Annotated[
        List[str],
        Field(default_factory=list, description="Named entities extracted from the query"),
    ]
    inferred_topics: Annotated[
        List[str],
        Field(default_factory=list, description="High-level topic labels"),
    ]
    expanded_terms: Annotated[
        List[str],
        Field(default_factory=list, description="Synonyms / acronym expansions"),
    ]
    inferred_document_types: Annotated[
        List[str],
        Field(default_factory=list, description="Expected document types (paper, FAQ, code, …)"),
    ]
    expected_answer_type: Annotated[
        AnswerType,
        Field(default=AnswerType.UNKNOWN, description="Expected shape of the answer"),
    ]

    # ---- Retrieval plan -----------------------------------------------------
    retrieval_intent: Annotated[
        RetrievalIntent,
        Field(default=RetrievalIntent.UNKNOWN, description="Classified retrieval intent"),
    ]
    retrieval_strategy: Annotated[
        RetrievalStrategy,
        Field(default=RetrievalStrategy.HYBRID, description="Recommended retrieval strategy"),
    ]
    retriever_hints: Annotated[
        RetrieverHints,
        Field(default_factory=RetrieverHints, description="Fine-grained hints for retrievers"),
    ]
    retrieval_plan: Annotated[
        Optional[RetrievalPlan],
        Field(
            default=None,
            description="Executable plan produced when the agent could see the corpus. "
            "None means no grounded planning ran and the caller should retrieve once, "
            "as it always has.",
        ),
    ]

    # ---- Quality signals ----------------------------------------------------
    confidence_score: Annotated[
        float,
        Field(default=0.0, ge=0.0, le=1.0, description="Agent's confidence in the output"),
    ]
    ambiguity_score: Annotated[
        float,
        Field(default=0.0, ge=0.0, le=1.0, description="Estimated query ambiguity (0=clear)"),
    ]
    reasoning: Annotated[
        str,
        Field(default="", description="Agent's chain-of-thought / explanation"),
    ]

    # ---- Traceability -------------------------------------------------------
    applied_tools: Annotated[
        List[str],
        Field(default_factory=list, description="Names of tools that ran successfully"),
    ]
    transformation_trace: Annotated[
        List[Dict[str, Any]],
        Field(default_factory=list, description="Ordered log of every transformation applied"),
    ]
    request_id: Annotated[
        Optional[UUID],
        Field(default=None, description="Echo of the input request_id for correlation"),
    ]


# ---------------------------------------------------------------------------
# Shared mutable state (passed between tools during a single execution)
# ---------------------------------------------------------------------------


class QueryTransformState(BaseModel):
    """
    Mutable working state shared across all tools in a single execution.

    Tools read from and write to this object.  The final state is used to
    build the ``QueryTransformOutput``.

    ``extra="allow"`` lets individual tools attach arbitrary intermediate
    data without modifying this schema.
    """

    model_config = ConfigDict(extra="allow")

    # Immutable originals
    original_query: str
    request_id: UUID

    # Working query — tools may update this
    working_query: str

    # Accumulated outputs
    rewritten_queries: List[str] = Field(default_factory=list)
    keyword_queries: List[str] = Field(default_factory=list)
    semantic_queries: List[str] = Field(default_factory=list)
    decomposed_queries: List[str] = Field(default_factory=list)
    hypothetical_document: Optional[str] = None
    expanded_terms: List[str] = Field(default_factory=list)

    # Metadata & filters
    metadata_filters: Dict[str, Any] = Field(default_factory=dict)
    temporal_constraint: Optional[TemporalConstraint] = None

    # Semantic enrichment
    extracted_entities: List[str] = Field(default_factory=list)
    inferred_topics: List[str] = Field(default_factory=list)
    inferred_document_types: List[str] = Field(default_factory=list)
    expected_answer_type: AnswerType = AnswerType.UNKNOWN
    retrieval_intent: RetrievalIntent = RetrievalIntent.UNKNOWN
    ambiguity_score: float = 0.0

    # Retrieval plan
    retrieval_strategy: RetrievalStrategy = RetrievalStrategy.HYBRID
    retriever_hints: RetrieverHints = Field(default_factory=RetrieverHints)
    retrieval_plan: Optional[RetrievalPlan] = None

    # Traceability
    transformations: List[Dict[str, Any]] = Field(default_factory=list)
    applied_tools: List[str] = Field(default_factory=list)
    intermediate_outputs: Dict[str, Any] = Field(default_factory=dict)

    # Quality
    confidence_score: float = 0.0
    reasoning_parts: List[str] = Field(default_factory=list)

    # Input context (read-only after init)
    conversation_history: List[Message] = Field(default_factory=list)
    user_context: Optional[Dict[str, Any]] = None
    retrieval_context: Optional[Dict[str, Any]] = None
    system_constraints: Optional[Dict[str, Any]] = None

    def record_transformation(
        self,
        tool_name: str,
        description: str,
        before: str,
        after: str,
        extra: Optional[Dict[str, Any]] = None,
    ) -> None:
        """Append a transformation event to the audit trail."""
        self.transformations.append(
            {
                "tool": tool_name,
                "description": description,
                "before": before,
                "after": after,
                "extra": extra or {},
            }
        )
        if tool_name not in self.applied_tools:
            self.applied_tools.append(tool_name)

    def add_reasoning(self, part: str) -> None:
        """Append a reasoning fragment."""
        self.reasoning_parts.append(part)

    def build_reasoning(self) -> str:
        """Concatenate all reasoning fragments."""
        return " | ".join(self.reasoning_parts)


# ---------------------------------------------------------------------------
# Tool-level contracts
# ---------------------------------------------------------------------------


class ToolConfig(BaseModel):
    """
    Per-tool configuration injected at execution time.

    Tools receive this alongside the shared state.
    ``extra="allow"`` lets each tool define its own keys.
    """

    model_config = ConfigDict(extra="allow")

    enabled: bool = True
    timeout_seconds: float = 30.0
    max_retries: int = 2
    # Tool-specific keys live in the extra dict


class ToolResult(BaseModel):
    """
    Standardised result returned by every tool.

    Tools mutate ``QueryTransformState`` in-place AND return a
    ``ToolResult`` for observability / error handling.
    """

    model_config = ConfigDict(extra="forbid")

    tool_name: str
    success: bool
    error: Optional[str] = None
    latency_ms: float = 0.0
    tokens_used: int = 0
    metadata: Dict[str, Any] = Field(default_factory=dict)


# ---------------------------------------------------------------------------
# Agent-level configuration
# ---------------------------------------------------------------------------


class ToolExecutionConfig(BaseModel):
    """Configuration for a single tool in the execution pipeline."""

    model_config = ConfigDict(extra="allow")

    name: Annotated[str, Field(description="Registered tool name")]
    enabled: bool = True
    order: Annotated[int, Field(default=0, description="Execution order (lower = earlier)")]
    config: ToolConfig = Field(default_factory=ToolConfig)
    depends_on: Annotated[
        List[str],
        Field(default_factory=list, description="Tool names that must succeed before this runs"),
    ]


class LLMProviderConfig(BaseModel):
    """LLM provider configuration."""

    model_config = ConfigDict(extra="allow")

    provider: Annotated[str, Field(description="'openai' | 'anthropic' | 'local' | custom")]
    model: str = "gpt-4o-mini"
    temperature: float = 0.0
    max_tokens: int = 1024
    timeout_seconds: float = 30.0
    max_retries: int = 3


def _default_llm_provider_config() -> LLMProviderConfig:
    """Keep the zero-arg QueryTransformConfig path valid for tests and DI fallbacks."""
    return LLMProviderConfig(
        provider="ollama",
        model="gemma4:31b-cloud",
        base_url="http://localhost:11434",
    )


class QueryTransformConfig(BaseModel):
    """
    Top-level configuration for the QueryTransformAgent.

    Loaded from YAML / dict at startup; controls every aspect of
    agent behaviour without touching source code.
    """

    model_config = ConfigDict(extra="forbid")

    # Tool pipeline
    tools: Annotated[
        List[ToolExecutionConfig],
        Field(default_factory=list, description="Ordered list of tools to execute"),
    ]

    # LLM
    llm: LLMProviderConfig = Field(default_factory=_default_llm_provider_config)

    # Retrieval strategy selection
    default_retrieval_strategy: RetrievalStrategy = RetrievalStrategy.HYBRID
    strategy_selection_enabled: bool = True

    # Query generation limits
    max_rewritten_queries: int = Field(default=3, ge=1, le=10)
    max_keyword_queries: int = Field(default=3, ge=1, le=10)
    max_semantic_queries: int = Field(default=3, ge=1, le=10)
    max_decomposed_queries: int = Field(default=5, ge=1, le=20)
    max_plan_steps: int = Field(default=6, ge=1, le=12)

    # Thresholds
    ambiguity_threshold: float = Field(
        default=0.6,
        ge=0.0,
        le=1.0,
        description="Ambiguity score above which rewriting is triggered",
    )
    confidence_threshold: float = Field(
        default=0.5,
        ge=0.0,
        le=1.0,
        description="Minimum confidence to emit output without fallback",
    )

    # Prompt management
    prompt_version: str = "v1"
    prompt_overrides: Dict[str, str] = Field(
        default_factory=dict,
        description="Map of prompt_key -> override template string",
    )

    # Domain injection
    domain_context: Optional[str] = Field(
        default=None,
        description="Domain-specific context injected into prompts",
    )
    ontology_terms: List[str] = Field(
        default_factory=list,
        description="Domain ontology terms for expansion",
    )

    # Observability
    enable_tracing: bool = True
    enable_token_tracking: bool = True
