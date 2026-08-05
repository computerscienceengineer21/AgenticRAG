"""
QueryTransformAgent — production-grade query transformation agent.

Responsibilities (what it DOES):
  - Accept a structured QueryTransformInput.
  - Run the configured tool pipeline via QueryTransformPlanner.
  - Assemble a deterministic QueryTransformOutput from final state.
  - Emit structured logs, metrics, and traces.

Non-responsibilities (what it does NOT do):
  - Retrieve documents.
  - Rerank results.
  - Generate final answers.
  - Store embeddings or manage vector DBs.

Architecture:
  - Extends BaseAgent for platform integration (DI, metrics, capabilities).
  - Delegates all transformation logic to tools via the planner.
  - Configuration-driven: behaviour is controlled by QueryTransformConfig.
  - Zero hardcoded decision trees or if-else routing chains.
"""

from __future__ import annotations

import time
from typing import Any, List, Optional
from uuid import UUID

import structlog

from packages.core.agents.base import BaseAgent
from packages.core.agents.capability import AgentCapability
from packages.core.context import ExecutionContext
from packages.core.metrics import MetricsCollector
from packages.core.registry import ToolRegistry
from packages.retrieval.query_transform.planner import QueryTransformPlanner
from packages.retrieval.query_transform.schemas import (
    Message,
    QueryTransformConfig,
    QueryTransformInput,
    QueryTransformOutput,
    QueryTransformState,
    RetrieverHints,
)
from packages.shared.types import AgentInput, AgentResult

logger = structlog.get_logger(__name__)


class QueryTransformAgent(BaseAgent):
    """
    Production-grade query transformation agent.

    Accepts a ``QueryTransformInput``, runs the configured tool pipeline,
    and returns a ``QueryTransformOutput`` containing a complete retrieval
    plan for downstream retrievers.

    The agent is framework-independent: it extends ``BaseAgent`` for
    platform integration but all transformation logic lives in tools.

    Example usage::

        agent = QueryTransformAgent(
            planner=planner,
            config=config,
            tool_registry=tool_registry,
            metrics_collector=metrics_collector,
        )

        output: QueryTransformOutput = await agent.transform(
            QueryTransformInput(user_query="What is RAG?")
        )
    """

    def __init__(
        self,
        planner: QueryTransformPlanner,
        config: QueryTransformConfig,
        tool_registry: ToolRegistry,
        metrics_collector: Optional[MetricsCollector] = None,
    ) -> None:
        """
        Args:
            planner:           Orchestrates tool execution.
            config:            Agent-level configuration.
            tool_registry:     Platform tool registry (for BaseAgent compat).
            metrics_collector: Optional metrics backend.
        """
        capabilities = [
            AgentCapability(
                name="query_transformation",
                supported_tasks=[
                    "rewrite_query",
                    "decompose_query",
                    "expand_query",
                    "infer_metadata_filters",
                    "classify_retrieval_intent",
                    "select_retrieval_strategy",
                    "generate_hyde_document",
                    "extract_entities",
                    "infer_temporal_constraints",
                ],
            )
        ]

        super().__init__(
            name="QueryTransformAgent",
            capabilities=capabilities,
            tool_registry=tool_registry,
            metrics_collector=metrics_collector,
        )

        self._planner = planner
        self._config = config

    # ------------------------------------------------------------------
    # Primary public API
    # ------------------------------------------------------------------

    async def transform(
        self,
        input_data: QueryTransformInput,
        context: Optional[ExecutionContext] = None,
    ) -> QueryTransformOutput:
        """
        Transform a user query into a structured retrieval plan.

        This is the preferred entry point for callers who work directly
        with ``QueryTransformInput`` / ``QueryTransformOutput`` types.

        Args:
            input_data: Structured query transform input.
            context:    Optional execution context for tracing.

        Returns:
            QueryTransformOutput with the complete retrieval plan.

        Raises:
            RuntimeError: If the transformation pipeline fails critically.
        """
        context = context or ExecutionContext()
        agent_input = AgentInput(
            data=input_data,
            parameters={},
            metadata={"execution_id": str(context.execution_id)},
        )
        result = await self.execute(agent_input, context)

        if not result.success:
            raise RuntimeError(f"QueryTransformAgent failed: {result.error}")

        return result.data  # type: ignore[return-value]

    # ------------------------------------------------------------------
    # BaseAgent implementation
    # ------------------------------------------------------------------

    async def _execute_internal(
        self,
        input_data: AgentInput,
        context: ExecutionContext,
        tool: Any,
    ) -> AgentResult:
        """
        Core execution logic — called by BaseAgent.execute() template method.

        Steps:
          1. Validate and unpack input.
          2. Initialise QueryTransformState.
          3. Check if tool_config override is provided in parameters.
          4. Run tool pipeline via planner (with override config if provided).
          5. Assemble QueryTransformOutput from final state.
          6. Emit metrics.
          7. Return AgentResult.
        """
        t0 = time.perf_counter()

        # ---- 1. Unpack input ------------------------------------------------
        # Handle both QueryTransformInput and dict input (from orchestrator)
        if isinstance(input_data.data, dict):
            # Input from orchestrator - construct QueryTransformInput
            from uuid import uuid4
            query_text = input_data.data.get("query", "")
            raw_history = input_data.data.get("conversation_history") or []
            conversation_history = []
            if isinstance(raw_history, list):
                for item in raw_history:
                    if not isinstance(item, dict):
                        continue
                    role = item.get("role")
                    content = item.get("content")
                    if role in {"user", "assistant", "system"} and isinstance(content, str) and content.strip():
                        conversation_history.append(
                            Message(role=role, content=content.strip())
                        )
            # Populated by the orchestrator from a probe retrieval pass: what the
            # corpus actually holds for this query, including any queryable table.
            # The prompt templates have always rendered this field; until the probe
            # existed there was never anything to put in it.
            raw_retrieval_context = input_data.data.get("retrieval_context")
            retrieval_context = (
                raw_retrieval_context if isinstance(raw_retrieval_context, dict) else None
            )
            qt_input = QueryTransformInput(
                user_query=query_text,
                conversation_history=conversation_history,
                retrieval_context=retrieval_context,
                request_id=uuid4(),
            )
        else:
            # Direct QueryTransformInput
            qt_input: QueryTransformInput = input_data.data
            
        log = self.logger.bind(
            request_id=str(qt_input.request_id),
            query_preview=qt_input.user_query[:80],
        )
        log.info("query_transform_started")

        # ---- 2. Initialise state --------------------------------------------
        state = QueryTransformState(
            original_query=qt_input.user_query,
            working_query=qt_input.user_query,
            request_id=qt_input.request_id,
            conversation_history=qt_input.conversation_history,
            user_context=qt_input.user_context,
            retrieval_context=qt_input.retrieval_context,
            system_constraints=qt_input.system_constraints,
        )

        # ---- 3. Check for tool_config override ------------------------------
        tool_config_override = input_data.parameters.get("tool_config")
        if tool_config_override:
            # Orchestration planner provided decision-tree-based tool config
            from packages.retrieval.query_transform.schemas import QueryTransformConfig
            override_config = QueryTransformConfig(**tool_config_override)
            
            # Create a new planner with the override config
            from packages.retrieval.query_transform.planner import QueryTransformPlanner
            from packages.retrieval.query_transform.tool_registry import QueryTransformToolRegistry
            
            # Use the existing tool registry from the original planner
            planner = QueryTransformPlanner(
                tool_registry=self._planner._registry,
                config=override_config,
            )
            log.info(
                "using_decision_tree_tool_config",
                num_tools=len(override_config.tools),
                tool_names=[t.name for t in override_config.tools],
            )
        else:
            # Use default planner
            planner = self._planner

        # ---- 4. Run tool pipeline -------------------------------------------
        tool_results = await planner.execute(state)

        # ---- 5. Assemble output ---------------------------------------------
        output = self._assemble_output(state, qt_input.request_id, tool_results)

        # ---- 5b. Write rich span attributes to current OTel span -----------
        try:
            import json as _json
            from opentelemetry import trace as _otel_trace
            from packages.observability.attributes import SpanAttributes as _SA

            _span = _otel_trace.get_current_span()
            if _span and _span.is_recording():
                _span.set_attribute(_SA.RAG_QUERY_ORIGINAL, qt_input.user_query[:500])
                _span.set_attribute(_SA.RAG_QUERY_NORMALIZED, output.normalized_query[:500])
                _span.set_attribute(_SA.RAG_QUERY_AMBIGUITY_SCORE, output.ambiguity_score)
                _span.set_attribute(_SA.RAG_QUERY_CONFIDENCE_SCORE, output.confidence_score)
                _span.set_attribute(
                    _SA.RAG_QUERY_RETRIEVAL_INTENT, output.retrieval_intent.value
                )
                _span.set_attribute(
                    _SA.RAG_QUERY_RETRIEVAL_STRATEGY, output.retrieval_strategy.value
                )

                if output.rewritten_queries:
                    _span.set_attribute(
                        _SA.RAG_QUERY_REWRITTEN,
                        _json.dumps(output.rewritten_queries[:5]),
                    )
                if output.keyword_queries:
                    _span.set_attribute(
                        _SA.RAG_QUERY_KEYWORDS,
                        _json.dumps(output.keyword_queries[:5]),
                    )
                if output.semantic_queries:
                    _span.set_attribute(
                        _SA.RAG_QUERY_SEMANTIC,
                        _json.dumps(output.semantic_queries[:5]),
                    )
                if output.decomposed_queries:
                    _span.set_attribute(
                        _SA.RAG_QUERY_DECOMPOSED,
                        _json.dumps(output.decomposed_queries[:5]),
                    )
                if output.hypothetical_document:
                    _span.set_attribute(
                        _SA.RAG_QUERY_HYDE_DOC, output.hypothetical_document[:500]
                    )
                if output.inferred_entities:
                    _span.set_attribute(
                        _SA.RAG_QUERY_ENTITIES, _json.dumps(output.inferred_entities[:20])
                    )
                if output.inferred_topics:
                    _span.set_attribute(
                        _SA.RAG_QUERY_TOPICS, _json.dumps(output.inferred_topics[:10])
                    )
                if output.metadata_filters:
                    _span.set_attribute(
                        _SA.RAG_QUERY_METADATA_FILTERS,
                        _json.dumps(output.metadata_filters),
                    )
                if output.temporal_constraint:
                    _span.set_attribute(
                        _SA.RAG_QUERY_TEMPORAL_CONSTRAINT,
                        _json.dumps(output.temporal_constraint.model_dump()),
                    )
                if output.applied_tools:
                    _span.set_attribute(
                        "rag.query_transform.applied_tools",
                        _json.dumps(output.applied_tools),
                    )
                if output.reasoning:
                    _span.set_attribute(
                        "rag.query_transform.reasoning", output.reasoning[:1000]
                    )
        except Exception:
            pass  # tracing must never break business logic

        # ---- 6. Metrics -----------------------------------------------------
        elapsed_ms = (time.perf_counter() - t0) * 1000
        total_tokens = sum(r.tokens_used for r in tool_results)

        log.info(
            "query_transform_completed",
            elapsed_ms=round(elapsed_ms, 2),
            total_tokens=total_tokens,
            num_rewrites=len(output.rewritten_queries),
            strategy=output.retrieval_strategy.value,
            confidence=round(output.confidence_score, 3),
        )

        if self.metrics_collector:
            await self.metrics_collector.record_latency(
                "query_transform.latency_ms", elapsed_ms
            )
            await self.metrics_collector.record_counter(
                "query_transform.executions"
            )
            if total_tokens:
                await self.metrics_collector.record_gauge(
                    "query_transform.tokens_used", float(total_tokens)
                )

        return AgentResult(
            success=True,
            data=output,
            metadata={
                "elapsed_ms": elapsed_ms,
                "total_tokens": total_tokens,
                "num_tools_run": len(tool_results),
            },
            execution_time_ms=elapsed_ms,
        )

    # ------------------------------------------------------------------
    # Output assembly
    # ------------------------------------------------------------------

    def _assemble_output(
        self,
        state: QueryTransformState,
        request_id: UUID,
        tool_results: list[Any],
    ) -> QueryTransformOutput:
        """
        Build a ``QueryTransformOutput`` from the final execution state.

        This is a pure data-assembly step — no LLM calls, no side effects.
        """
        # Compute overall confidence from tool success rate
        num_tools = len(tool_results)
        num_succeeded = sum(1 for r in tool_results if r.success)
        confidence = (num_succeeded / num_tools) if num_tools else 0.0

        # Clamp query lists to configured maximums
        rewritten = _dedup(state.rewritten_queries)[: self._config.max_rewritten_queries]
        keyword = _dedup(state.keyword_queries)[: self._config.max_keyword_queries]
        semantic = _dedup(state.semantic_queries)[: self._config.max_semantic_queries]
        decomposed = _dedup(state.decomposed_queries)[: self._config.max_decomposed_queries]

        return QueryTransformOutput(
            # Core query representations
            normalized_query=state.working_query,
            rewritten_queries=rewritten,
            keyword_queries=keyword,
            semantic_queries=semantic,
            decomposed_queries=decomposed,
            hypothetical_document=state.hypothetical_document,
            # Metadata filters
            metadata_filters=state.metadata_filters,
            temporal_constraint=state.temporal_constraint,
            # Semantic enrichment
            inferred_entities=_dedup(state.extracted_entities),
            inferred_topics=_dedup(state.inferred_topics),
            expanded_terms=_dedup(state.expanded_terms),
            inferred_document_types=_dedup(state.inferred_document_types),
            expected_answer_type=state.expected_answer_type,
            # Retrieval plan
            retrieval_intent=state.retrieval_intent,
            retrieval_strategy=state.retrieval_strategy,
            retriever_hints=state.retriever_hints,
            # None unless the grounded planning tool ran; callers treat that as
            # "retrieve once", which is what the pipeline did before it existed.
            retrieval_plan=state.retrieval_plan,
            # Quality signals
            confidence_score=round(confidence, 4),
            ambiguity_score=round(state.ambiguity_score, 4),
            reasoning=state.build_reasoning(),
            # Traceability
            applied_tools=state.applied_tools,
            transformation_trace=state.transformations,
            request_id=request_id,
        )


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _dedup(items: List[str]) -> List[str]:
    """Return deduplicated list preserving insertion order."""
    seen: set[str] = set()
    result: List[str] = []
    for item in items:
        if item and item not in seen:
            seen.add(item)
            result.append(item)
    return result
