"""Retrieval agent for document retrieval — instrumented with Phoenix tracing."""

from __future__ import annotations

import structlog
from typing import Any, Dict, Optional

from packages.core.agents.base import BaseAgent
from packages.core.agents.capability import AgentCapability
from packages.core.context import ExecutionContext
from packages.core.metrics import MetricsCollector
from packages.core.registry import StrategyRegistry, ToolRegistry
from packages.retrieval.bootstrap import register_retrieval_strategies
from packages.retrieval.sparse_store.elasticsearch_store import ElasticsearchSparseStore
from packages.retrieval.routing import resolve_retrieval_parameters
from packages.shared.types import AgentInput, AgentResult, Query, RetrievalResult
from packages.observability.decorators import (
    trace_agent, trace_tool, trace_llm, trace_retrieval, 
    trace_reranker, trace_pipeline, trace_generation, 
    trace_ingestion, trace_evaluation
)

logger = structlog.get_logger(__name__)


class RetrievalAgent(BaseAgent):
    """
    Agent responsible for retrieving relevant documents.

    Sparse / hybrid BM25 (production)::

        context.metadata["sparse_store"] = ElasticsearchSparseStore(...)
        (index via SparseIndexAgent or ``index_chunks()``)

    Qdrant + BGE-M3 for default ``dense`` and hybrid dense branch::

        context.metadata["vector_store"] = QdrantVectorStore(...)

    Chroma + BGE-M3 for explicit ``dense_bge_m3``::

        context.metadata["vector_store"] = ChromaVectorStore(...)
        vector_store.index_chunks(chunks)

    Strategies (dense, dense_bge_m3, sparse, hybrid) are registered via
    :func:`packages.retrieval.bootstrap.register_retrieval_strategies` or
    :meth:`RetrievalAgent.create_with_defaults`.
    """

    def __init__(
        self,
        strategy_registry: StrategyRegistry,
        tool_registry: ToolRegistry,
        metrics_collector: Optional[MetricsCollector] = None,
    ) -> None:
        """Initialize retrieval agent."""
        capabilities = [
            AgentCapability(
                name="document_retrieval",
                supported_tasks=["dense_retrieval", "sparse_retrieval", "hybrid_retrieval"],
            )
        ]


        super().__init__(
            name="RetrievalAgent",
            capabilities=capabilities,
            tool_registry=tool_registry,
            metrics_collector=metrics_collector,
        )


        self.strategy_registry = strategy_registry

    @classmethod
    def create_with_defaults(
        cls,
        metrics_collector: Optional[MetricsCollector] = None,
    ) -> "RetrievalAgent":
        """Build agent with an in-process registry and retrieval strategies registered."""
        registry = StrategyRegistry()
        register_retrieval_strategies(registry)
        return cls(
            strategy_registry=registry,
            tool_registry=ToolRegistry(),
            metrics_collector=metrics_collector,
        )

    @staticmethod
    def build_parameters(
        query: Query,
        *,
        strategy: Optional[str] = None,
        top_k: Optional[int] = None,
        extra: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """
        Merge decision-tree routing (from query metadata) with explicit overrides.

        Expected metadata keys (from query transform, mocked in tests):
        ``query_type``, ``document_type``, ``clarification_needed``, ``need_diversity``.
        """
        meta = query.metadata or {}
        sanitized_overrides = {
            key: value for key, value in (extra or {}).items() if value is not None
        }
        routed = resolve_retrieval_parameters(
            query_type=meta.get("query_type"),
            document_type=meta.get("document_type"),
            clarification_needed=bool(meta.get("clarification_needed", False)),
            need_diversity=bool(meta.get("need_diversity", False)),
            overrides=sanitized_overrides,
        )
        if strategy is not None:
            routed["strategy"] = strategy
        if top_k is not None:
            routed["top_k"] = top_k
        return routed

    @trace_agent(name="RetrievalAgent")
    async def _execute_internal(
        self,
        input_data: AgentInput,
        context: ExecutionContext,
        tool: Optional[Any],
    ) -> AgentResult:
        """Execute retrieval with tracing."""
        self.logger.info("retrieval_started")

        query = input_data.data
        if not isinstance(query, Query):
            return AgentResult(
                success=False,
                data=None,
                error="RetrievalAgent expects AgentInput.data to be a Query",
            )

        params = self.build_parameters(
            query,
            strategy=input_data.parameters.get("strategy"),
            top_k=input_data.parameters.get("top_k"),
            extra={k: v for k, v in input_data.parameters.items() if k not in {"strategy", "top_k"}},
        )
        strategy_name = params["strategy"]
        top_k = int(params.get("top_k", 5))

        if strategy_name in {"sparse", "hybrid"}:
            try:
                self._validate_sparse_backend(context, params)
            except (ValueError, TypeError) as exc:
                return AgentResult(success=False, data=None, error=str(exc))

        dense_backend = str(params.get("dense_backend", "qdrant")).lower()
        if strategy_name in {"dense", "dense_qdrant"} or (
            strategy_name == "hybrid"
            and dense_backend in {"qdrant", "dense_qdrant", "default"}
        ):
            if context.get_metadata("vector_store") is None:
                return AgentResult(
                    success=False,
                    data=None,
                    error="vector_store missing from context (QdrantVectorStore required)",
                )

        if strategy_name == "dense_bge_m3" or (
            strategy_name == "hybrid"
            and dense_backend in {"chroma", "dense_bge_m3"}
        ):
            if context.get_metadata("vector_store") is None:
                return AgentResult(
                    success=False,
                    data=None,
                    error="vector_store missing from context (ChromaVectorStore required)",
                )

        try:
            strategy_class = self.strategy_registry.get_strategy("retrieval", strategy_name)
            strategy = strategy_class(config=params)
        except KeyError:
            return AgentResult(
                success=False,
                data=None,
                error=f"Retrieval strategy '{strategy_name}' not found",
            )


        try:
            retrieval_result = await strategy.execute(query, context)
            corpus_source = context.get_metadata("corpus_source")
            corpus_source_kind = context.get_metadata("corpus_source_kind") or "durable_store_only"
            has_sparse_store = context.get_metadata("sparse_store") is not None
            query_corpus_id = (query.metadata or {}).get("corpus_id")
            retrieved_document_ids = sorted({chunk.document_id for chunk in retrieval_result.chunks if chunk.document_id})
            retrieval_result.metadata = {
                **dict(retrieval_result.metadata or {}),
                "query_text": query.text,
                "query_id": query.id,
                "query_metadata": dict(query.metadata or {}),
                "corpus_source": corpus_source,
                "corpus_source_kind": corpus_source_kind,
                "has_sparse_store": has_sparse_store,
                "corpus_id": query_corpus_id,
                "document_ids": retrieved_document_ids,
            }

            # Enrich the active span with routing metadata
            try:
                import json as _json
                from opentelemetry import trace as _otel_trace
                from packages.observability.attributes import SpanAttributes as _SA

                _span = _otel_trace.get_current_span()
                if _span and _span.is_recording():
                    _span.set_attribute(_SA.RETRIEVAL_STRATEGY, strategy_name)
                    _span.set_attribute(_SA.RETRIEVAL_TOP_K, top_k)
                    _span.set_attribute(
                        _SA.RETRIEVAL_USE_MMR, bool(params.get("use_mmr", False))
                    )
                    _span.set_attribute(
                        _SA.RETRIEVAL_NUM_RESULTS, len(retrieval_result.chunks)
                    )
                    if query_corpus_id:
                        _span.set_attribute(_SA.RETRIEVAL_CORPUS_ID, str(query_corpus_id))
                    if retrieved_document_ids:
                        _span.set_attribute(
                            _SA.RETRIEVAL_DOCUMENT_IDS, _json.dumps(retrieved_document_ids[:50])
                        )
                    _span.set_attribute(
                        "rag.retrieval.corpus_source_kind", str(corpus_source_kind)
                    )
                    _span.set_attribute(
                        "rag.retrieval.has_sparse_store", has_sparse_store
                    )
                    if corpus_source:
                        _span.set_attribute(
                            "rag.retrieval.corpus_source", str(corpus_source)
                        )
                    if params:
                        _span.set_attribute(
                            "rag.retrieval.routing_params", _json.dumps(params)
                        )
                    # Capture scores if available
                    scores = getattr(retrieval_result, "scores", [])
                    if scores:
                        _span.set_attribute(
                            _SA.RETRIEVAL_SCORES,
                            _json.dumps([round(float(s), 4) for s in scores[:20]]),
                        )
                    # Capture chunk previews
                    chunk_summary = [
                        {
                            "rank": i,
                            "id": getattr(c, "id", ""),
                            "source": getattr(c, "source", ""),
                            "score": round(float(scores[i]), 4) if i < len(scores) else 0.0,
                            "preview": str(getattr(c, "content", ""))[:150],
                        }
                        for i, c in enumerate(retrieval_result.chunks[:20])
                    ]
                    if chunk_summary:
                        _span.set_attribute(
                            _SA.RETRIEVAL_CHUNKS, _json.dumps(chunk_summary)
                        )
            except Exception:
                pass  # tracing must never break business logic

            return AgentResult(
                success=True,
                data=retrieval_result,
                metadata={
                    "strategy": strategy_name,
                    "num_results": len(retrieval_result.chunks),
                    "top_k": top_k,
                    "routing": params,
                    "corpus_source": corpus_source,
                    "corpus_source_kind": corpus_source_kind,
                    "has_sparse_store": has_sparse_store,
                    "corpus_id": query_corpus_id,
                    "document_ids": retrieved_document_ids,
                },
            )
        except Exception as e:
            self.logger.error("retrieval_failed", error=str(e))
            return AgentResult(success=False, data=None, error=str(e))

    @staticmethod
    def _validate_sparse_backend(context: ExecutionContext, params: Dict[str, Any]) -> None:
        backend = str(params.get("sparse_backend", "elasticsearch")).lower()
        if backend not in {"", "elasticsearch", "es"}:
            raise ValueError(f"Unsupported sparse backend '{backend}'. Expected Elasticsearch.")
        RetrievalAgent._sparse_store_from_context(context)

    @staticmethod
    def _sparse_store_from_context(context: ExecutionContext) -> ElasticsearchSparseStore:
        store = context.get_metadata("sparse_store")
        if store is None:
            raise ValueError(
                "No sparse_store in context. Set context.metadata['sparse_store'] to an "
                "ElasticsearchSparseStore."
            )
        if not isinstance(store, ElasticsearchSparseStore):
            raise TypeError("context.metadata['sparse_store'] must be an ElasticsearchSparseStore")
        if store.count == 0:
            raise ValueError("Elasticsearch index is empty; index chunks before retrieval.")
        return store

    @trace_retrieval(retrieval_type="configurable", capture_chunks=True)
    async def retrieve(
        self,
        query: Query,
        strategy: Optional[str] = None,
        top_k: Optional[int] = None,
        context: Optional[ExecutionContext] = None,
        **parameters: Any,
    ) -> RetrievalResult:
        """
        Retrieve relevant documents.

        Args:
            query: Query object (routing hints in ``query.metadata``)
            strategy: Override routed strategy name
            top_k: Override routed top_k
            context: Must include durable retrieval stores in metadata
            **parameters: Extra strategy params (fusion, alpha, use_mmr, …)
        """
        context = context or ExecutionContext()
        params = self.build_parameters(query, strategy=strategy, top_k=top_k, extra=parameters)
        effective_strategy = params.get("strategy", strategy or "dense")

        if effective_strategy in {"sparse", "hybrid"}:
            self._validate_sparse_backend(context, params)
        dense_backend = str(params.get("dense_backend", parameters.get("dense_backend", "qdrant"))).lower()
        if effective_strategy in {"dense", "dense_qdrant"} or (
            effective_strategy == "hybrid"
            and dense_backend in {"qdrant", "dense_qdrant", "default"}
        ):
            if "vector_store" not in context.metadata:
                raise ValueError(
                    "context.metadata['vector_store'] (QdrantVectorStore) is required for dense retrieval"
                )
        if effective_strategy in {"dense_bge_m3"} or (
            effective_strategy == "hybrid"
            and dense_backend in {"chroma", "dense_bge_m3"}
        ):
            if "vector_store" not in context.metadata:
                raise ValueError(
                    "context.metadata['vector_store'] (ChromaVectorStore) is required for BGE-M3 retrieval"
                )

        input_data = AgentInput(data=query, parameters=params)
        result = await self.execute(input_data, context)

        if not result.success:
            raise RuntimeError(f"Retrieval failed: {result.error}")

        return result.data
