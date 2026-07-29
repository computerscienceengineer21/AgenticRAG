"""
Canonical span attribute key constants.

Every span attribute written anywhere in the platform MUST use a key
from this module.  This guarantees consistent naming across all traces,
makes Phoenix dashboards predictable, and prevents typo-driven gaps.

Naming convention:  <domain>.<sub_domain>.<field>
  e.g.  rag.retrieval.top_k
        rag.llm.model
        rag.agent.name
"""

from __future__ import annotations


class SpanAttributes:
    """
    Canonical attribute keys for all RAG platform spans.

    Usage::

        span.set_attribute(SpanAttributes.RAG_QUERY_TEXT, query)
        span.set_attribute(SpanAttributes.LLM_MODEL, "gpt-4o-mini")
    """

    # -----------------------------------------------------------------------
    # Service / request identity
    # -----------------------------------------------------------------------
    SERVICE_NAME = "service.name"
    SERVICE_VERSION = "service.version"
    ENVIRONMENT = "deployment.environment"

    REQUEST_ID = "rag.request_id"
    EXECUTION_ID = "rag.execution_id"
    SESSION_ID = "rag.session_id"
    USER_ID = "rag.user_id"
    TRACE_TYPE = "rag.trace_type"          # query | ingestion | evaluation

    # -----------------------------------------------------------------------
    # Query / input
    # -----------------------------------------------------------------------
    RAG_QUERY_TEXT = "rag.query.text"
    RAG_QUERY_NORMALIZED = "rag.query.normalized"
    RAG_QUERY_ORIGINAL = "rag.query.original"
    RAG_QUERY_REWRITTEN = "rag.query.rewritten_queries"   # JSON array
    RAG_QUERY_KEYWORDS = "rag.query.keyword_queries"      # JSON array
    RAG_QUERY_SEMANTIC = "rag.query.semantic_queries"     # JSON array
    RAG_QUERY_DECOMPOSED = "rag.query.decomposed_queries" # JSON array
    RAG_QUERY_HYDE_DOC = "rag.query.hypothetical_document"
    RAG_QUERY_AMBIGUITY_SCORE = "rag.query.ambiguity_score"
    RAG_QUERY_CONFIDENCE_SCORE = "rag.query.confidence_score"
    RAG_QUERY_RETRIEVAL_INTENT = "rag.query.retrieval_intent"
    RAG_QUERY_TYPE = "rag.query.type"                      # factoid | conceptual | multi_hop | comparison | summarization | code_docs
    RAG_QUERY_RETRIEVAL_STRATEGY = "rag.query.retrieval_strategy"
    RAG_QUERY_CORPUS_ID = "rag.query.corpus_id"
    RAG_QUERY_DOCUMENT_ID = "rag.query.document_id"
    RAG_QUERY_ENTITIES = "rag.query.inferred_entities"    # JSON array
    RAG_QUERY_TOPICS = "rag.query.inferred_topics"        # JSON array
    RAG_QUERY_METADATA_FILTERS = "rag.query.metadata_filters"  # JSON object
    RAG_QUERY_TEMPORAL_CONSTRAINT = "rag.query.temporal_constraint"  # JSON
    RAG_QUERY_REWRITE_QUALITY_DIVERSITY = "rag.query.rewrite_quality.diversity_score"
    RAG_QUERY_REWRITE_QUALITY_COUNT = "rag.query.rewrite_quality.count"
    RAG_QUERY_ROUTING_DECISIONS = "rag.query.routing_decisions"  # JSON object

    # -----------------------------------------------------------------------
    # Agent
    # -----------------------------------------------------------------------
    AGENT_NAME = "rag.agent.name"
    AGENT_ID = "rag.agent.id"
    AGENT_TYPE = "rag.agent.type"
    AGENT_SUCCESS = "rag.agent.success"
    AGENT_ERROR = "rag.agent.error"
    AGENT_LATENCY_MS = "rag.agent.latency_ms"
    AGENT_INPUT_TYPE = "rag.agent.input_type"
    AGENT_OUTPUT_TYPE = "rag.agent.output_type"

    # -----------------------------------------------------------------------
    # Tool (QueryTransform tools)
    # -----------------------------------------------------------------------
    TOOL_NAME = "rag.tool.name"
    TOOL_SUCCESS = "rag.tool.success"
    TOOL_ERROR = "rag.tool.error"
    TOOL_LATENCY_MS = "rag.tool.latency_ms"
    TOOL_TOKENS_USED = "rag.tool.tokens_used"
    TOOL_SKIPPED = "rag.tool.skipped"
    TOOL_SKIP_REASON = "rag.tool.skip_reason"

    # -----------------------------------------------------------------------
    # LLM call
    # -----------------------------------------------------------------------
    LLM_PROVIDER = "rag.llm.provider"
    LLM_MODEL = "rag.llm.model"
    LLM_TEMPERATURE = "rag.llm.temperature"
    LLM_MAX_TOKENS = "rag.llm.max_tokens"
    LLM_TOKENS_INPUT = "rag.llm.tokens.input"
    LLM_TOKENS_OUTPUT = "rag.llm.tokens.output"
    LLM_TOKENS_TOTAL = "rag.llm.tokens.total"
    LLM_COST = "rag.llm.cost_usd"
    LLM_LATENCY_MS = "rag.llm.latency_ms"
    LLM_FINISH_REASON = "rag.llm.finish_reason"
    LLM_RETRIES = "rag.llm.retries"
    LLM_ERROR = "rag.llm.error"
    LLM_STREAMING = "rag.llm.streaming"
    LLM_STRUCTURED_OUTPUT = "rag.llm.structured_output"
    LLM_STRUCTURED_OUTPUT_VALID = "rag.llm.structured_output_valid"

    # Prompt capture (may be redacted by privacy policy)
    LLM_PROMPT_SYSTEM = "rag.llm.prompt.system"
    LLM_PROMPT_USER = "rag.llm.prompt.user"
    LLM_PROMPT_TEMPLATE_KEY = "rag.llm.prompt.template_key"
    LLM_PROMPT_TEMPLATE_VERSION = "rag.llm.prompt.template_version"
    LLM_PROMPT_VARIABLES = "rag.llm.prompt.variables"    # JSON object
    LLM_RESPONSE_TEXT = "rag.llm.response.text"
    LLM_CONTEXT_WINDOW_USED_PCT = "rag.llm.context_window_used_pct"

    # -----------------------------------------------------------------------
    # Retrieval
    # -----------------------------------------------------------------------
    RETRIEVAL_TYPE = "rag.retrieval.type"          # dense | sparse | hybrid | graph
    RETRIEVAL_STRATEGY = "rag.retrieval.strategy"
    RETRIEVAL_TOP_K = "rag.retrieval.top_k"
    RETRIEVAL_LATENCY_MS = "rag.retrieval.latency_ms"
    RETRIEVAL_NUM_RESULTS = "rag.retrieval.num_results"
    RETRIEVAL_INDEX_NAME = "rag.retrieval.index_name"
    RETRIEVAL_EMBEDDING_MODEL = "rag.retrieval.embedding_model"
    RETRIEVAL_VECTOR_STORE = "rag.retrieval.vector_store"
    RETRIEVAL_METADATA_FILTERS = "rag.retrieval.metadata_filters"  # JSON
    RETRIEVAL_USE_MMR = "rag.retrieval.use_mmr"
    RETRIEVAL_FETCH_PARENT = "rag.retrieval.fetch_parent_chunks"
    RETRIEVAL_CHUNKS = "rag.retrieval.chunks"              # JSON array
    RETRIEVAL_SCORES = "rag.retrieval.scores"              # JSON array
    RETRIEVAL_ERROR = "rag.retrieval.error"
    RETRIEVAL_CORPUS_ID = "rag.retrieval.corpus_id"
    RETRIEVAL_DOCUMENT_IDS = "rag.retrieval.document_ids"  # JSON array

    # Vector search sub-span
    VECTOR_SEARCH_LATENCY_MS = "rag.retrieval.vector_search.latency_ms"
    VECTOR_SEARCH_QUERY_VECTOR_DIM = "rag.retrieval.vector_search.query_dim"

    # BM25 / sparse sub-span
    SPARSE_SEARCH_LATENCY_MS = "rag.retrieval.sparse_search.latency_ms"
    SPARSE_SEARCH_ALGORITHM = "rag.retrieval.sparse_search.algorithm"

    # Hybrid fusion
    HYBRID_DENSE_WEIGHT = "rag.retrieval.hybrid.dense_weight"
    HYBRID_SPARSE_WEIGHT = "rag.retrieval.hybrid.sparse_weight"
    HYBRID_FUSION_METHOD = "rag.retrieval.hybrid.fusion_method"

    # -----------------------------------------------------------------------
    # Chunk attribution
    # -----------------------------------------------------------------------
    CHUNK_ID = "rag.chunk.id"
    CHUNK_DOCUMENT_ID = "rag.chunk.document_id"
    CHUNK_SOURCE = "rag.chunk.source"
    CHUNK_INDEX = "rag.chunk.index"
    CHUNK_RETRIEVAL_RANK = "rag.chunk.retrieval_rank"
    CHUNK_RETRIEVAL_SCORE = "rag.chunk.retrieval_score"
    CHUNK_RERANK_SCORE = "rag.chunk.rerank_score"
    CHUNK_SELECTED = "rag.chunk.selected_for_context"
    CHUNK_CONTENT_PREVIEW = "rag.chunk.content_preview"   # first 200 chars

    # -----------------------------------------------------------------------
    # Reranking
    # -----------------------------------------------------------------------
    RERANKER_TYPE = "rag.reranker.type"
    RERANKER_MODEL = "rag.reranker.model"
    RERANKER_LATENCY_MS = "rag.reranker.latency_ms"
    RERANKER_INPUT_COUNT = "rag.reranker.input_count"
    RERANKER_OUTPUT_COUNT = "rag.reranker.output_count"
    RERANKER_SCORES = "rag.reranker.scores"               # JSON array
    RERANKER_ERROR = "rag.reranker.error"

    # -----------------------------------------------------------------------
    # Ingestion
    # -----------------------------------------------------------------------
    INGESTION_DOCUMENT_COUNT = "rag.ingestion.document_count"
    INGESTION_CHUNK_COUNT = "rag.ingestion.chunk_count"
    INGESTION_PARSER_STRATEGY = "rag.ingestion.parser_strategy"
    INGESTION_CHUNKING_STRATEGY = "rag.ingestion.chunking_strategy"
    INGESTION_EMBEDDING_STRATEGY = "rag.ingestion.embedding_strategy"
    INGESTION_EVALUATION_MODE = "rag.ingestion.evaluation_mode"
    INGESTION_SOURCE_PATH = "rag.ingestion.source_path"
    INGESTION_FILE_EXTENSION = "rag.ingestion.file_extension"
    INGESTION_MIME_TYPE = "rag.ingestion.mime_type"
    INGESTION_DOCUMENT_CATEGORY = "rag.ingestion.document_category"
    INGESTION_CLASSIFICATION_CONFIDENCE = "rag.ingestion.classification_confidence"
    INGESTION_CLASSIFICATION_SIGNALS = "rag.ingestion.classification_signals"
    INGESTION_CLASSIFICATION_LABELS = "rag.ingestion.classification_labels"
    INGESTION_DOCUMENT_FEATURES = "rag.ingestion.document_features"
    INGESTION_PARSER_CHAIN = "rag.ingestion.parser_chain"
    INGESTION_CHUNKER_CHAIN = "rag.ingestion.chunker_chain"
    INGESTION_REQUIRE_OCR = "rag.ingestion.require_ocr"
    INGESTION_TABLE_MODE = "rag.ingestion.table_mode"
    INGESTION_MULTIMODAL_MODE = "rag.ingestion.multimodal_mode"
    INGESTION_PLANNER_SIGNALS = "rag.ingestion.planner.signals"
    INGESTION_PLANNER_TOOLS = "rag.ingestion.planner.tools_used"
    INGESTION_LLM_DECISION = "rag.ingestion.planner.llm_decision"
    INGESTION_PLAN_STEPS = "rag.ingestion.plan.steps"
    INGESTION_EXECUTED_STRATEGY = "rag.ingestion.executed_strategy"
    INGESTION_EXECUTOR = "rag.ingestion.executor"
    INGESTION_LATENCY_MS = "rag.ingestion.latency_ms"
    INGESTION_ERROR = "rag.ingestion.error"
    INGESTION_CORPUS_ID = "rag.ingestion.corpus_id"
    INGESTION_DOCUMENT_IDS = "rag.ingestion.document_ids"  # JSON array

    # -----------------------------------------------------------------------
    # Generation
    # -----------------------------------------------------------------------
    GENERATION_STRATEGY = "rag.generation.strategy"
    GENERATION_LATENCY_MS = "rag.generation.latency_ms"
    GENERATION_RESPONSE_TEXT = "rag.generation.response_text"
    GENERATION_CITATIONS = "rag.generation.citations"     # JSON array
    GENERATION_ERROR = "rag.generation.error"
    GENERATION_CORPUS_ID = "rag.generation.corpus_id"
    GENERATION_DOCUMENT_IDS = "rag.generation.document_ids"  # JSON array

    # -----------------------------------------------------------------------
    # Evaluation
    # -----------------------------------------------------------------------
    EVAL_TYPE = "rag.eval.type"
    EVAL_SCORE = "rag.eval.score"
    EVAL_METRICS = "rag.eval.metrics"                     # JSON object
    EVAL_LATENCY_MS = "rag.eval.latency_ms"
    EVAL_HALLUCINATION_SCORE = "rag.eval.hallucination_score"
    EVAL_FAITHFULNESS_SCORE = "rag.eval.faithfulness_score"
    EVAL_RELEVANCE_SCORE = "rag.eval.relevance_score"
    EVAL_CONTEXT_PRECISION = "rag.eval.context_precision"
    EVAL_CONTEXT_UTILIZATION_SCORE = "rag.eval.context_utilization_score"
    EVAL_ANSWER_RELEVANCE = "rag.eval.answer_relevance"
    EVAL_ANSWER_RELEVANCY_SCORE = "rag.eval.answer_relevancy_score"
    EVAL_GROUNDEDNESS_SCORE = "rag.eval.groundedness_score"
    EVAL_RETRIEVAL_RELEVANCE_SCORE = "rag.eval.retrieval_relevance_score"
    EVAL_ANSWER_RELEVANCE_SCORE = "rag.eval.answer_relevance_score"
    EVAL_OVERALL_QUERY_QUALITY_SCORE = "rag.eval.overall_query_quality_score"
    EVAL_ERROR = "rag.eval.error"

    # -----------------------------------------------------------------------
    # Orchestrator / pipeline
    # -----------------------------------------------------------------------
    PIPELINE_NAME = "rag.pipeline.name"
    PIPELINE_STEP_COUNT = "rag.pipeline.step_count"
    PIPELINE_LATENCY_MS = "rag.pipeline.latency_ms"
    PIPELINE_SUCCESS = "rag.pipeline.success"
    PIPELINE_ERROR = "rag.pipeline.error"
    PLAN_ID = "rag.plan.id"
    PLAN_STEP_NAME = "rag.plan.step_name"
    PLAN_STEP_AGENT = "rag.plan.step_agent"

    # -----------------------------------------------------------------------
    # Context construction
    # -----------------------------------------------------------------------
    CONTEXT_SELECTED_COUNT = "rag.context.selected_count"
    CONTEXT_DISCARDED_COUNT = "rag.context.discarded_count"
    CONTEXT_TOTAL_TOKENS = "rag.context.total_tokens"
    CONTEXT_MAX_TOKENS = "rag.context.max_tokens"
    CONTEXT_TRUNCATED = "rag.context.truncated"
    CONTEXT_SELECTED_CHUNKS = "rag.context.selected_chunks"     # JSON array
    CONTEXT_DISCARDED_CHUNKS = "rag.context.discarded_chunks"   # JSON array

    # Extended reranker
    RERANKER_RANK_DELTAS = "rag.reranker.rank_deltas"           # JSON array

    # -----------------------------------------------------------------------
    # Ingestion success (referenced in decorators)
    # -----------------------------------------------------------------------
    INGESTION_SUCCESS = "rag.ingestion.success"

    # -----------------------------------------------------------------------
    # Error / exception
    # -----------------------------------------------------------------------
    ERROR_TYPE = "error.type"
    ERROR_MESSAGE = "error.message"
    ERROR_STACK_TRACE = "error.stack_trace"
    RETRY_COUNT = "rag.retry_count"

    # -----------------------------------------------------------------------
    # Span kind labels (used as span name prefixes)
    # -----------------------------------------------------------------------
    KIND_AGENT = "agent"
    KIND_TOOL = "tool"
    KIND_LLM = "llm"
    KIND_RETRIEVAL = "retrieval"
    KIND_RERANKER = "reranker"
    KIND_INGESTION = "ingestion"
    KIND_GENERATION = "generation"
    KIND_EVALUATION = "evaluation"
    KIND_PIPELINE = "pipeline"
    KIND_ORCHESTRATOR = "orchestrator"
