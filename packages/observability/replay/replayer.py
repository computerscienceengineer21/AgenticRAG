"""
QueryReplayer — reconstruct and re-execute queries from Phoenix traces.

Given a trace ID, this module:
  1. Fetches the span tree from Phoenix via its HTTP API
  2. Extracts query, retrieval results, context, prompt, and answer
  3. Supports partial replay (retrieval-only, generation-only, or full)

Usage::

    replayer = QueryReplayer(config)

    # Reconstruct from trace (no re-execution)
    result = await replayer.reconstruct(trace_id="abc123")
    print(result.original_query)
    print(result.retrieved_chunks)

    # Full replay (re-run the pipeline)
    result = await replayer.full_replay(trace_id="abc123", orchestrator=orch)

    # Generation-only replay (reuse retrieved chunks, regenerate answer)
    result = await replayer.generation_replay(
        trace_id="abc123", generation_agent=gen_agent
    )
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any

import httpx
import structlog

from packages.observability.config import ObservabilityConfig

logger = structlog.get_logger(__name__)


@dataclass
class ReplayResult:
    """
    Result of reconstructing or replaying a traced query.

    Attributes:
        trace_id:            Original trace ID.
        original_query:      Query text captured in the trace.
        rewritten_queries:   Query transform outputs from the trace.
        routing_strategy:    Retrieval strategy selected during the trace.
        routing_decisions:   Dict of routing metadata from the trace.
        retrieved_chunks:    Chunks returned by the retriever.
        retrieval_scores:    Similarity scores from retrieval.
        reranked_chunks:     Chunks after reranking (if captured).
        rerank_scores:       Reranker scores.
        context_used:        Context string sent to the LLM.
        prompt_used:         Full prompt sent to the LLM.
        model:               LLM model used.
        original_answer:     Answer from the original trace.
        replayed_answer:     Answer from the replay run (None if reconstruct-only).
        span_attributes:     Raw span attributes for debugging.
        success:             Whether reconstruction was successful.
        error:               Error message if reconstruction failed.
    """

    trace_id: str
    original_query: str = ""
    rewritten_queries: list[str] = field(default_factory=list)
    routing_strategy: str = ""
    routing_decisions: dict[str, Any] = field(default_factory=dict)
    retrieved_chunks: list[dict[str, Any]] = field(default_factory=list)
    retrieval_scores: list[float] = field(default_factory=list)
    reranked_chunks: list[dict[str, Any]] = field(default_factory=list)
    rerank_scores: list[float] = field(default_factory=list)
    context_used: str = ""
    prompt_used: str = ""
    model: str = ""
    original_answer: str = ""
    replayed_answer: str | None = None
    span_attributes: dict[str, Any] = field(default_factory=dict)
    success: bool = False
    error: str = ""


class QueryReplayer:
    """
    Reconstructs query executions from Phoenix trace data.

    Connects to Phoenix's REST API to fetch span trees, then
    extracts all observable pipeline state from span attributes.
    """

    def __init__(self, config: ObservabilityConfig) -> None:
        self._config = config
        self._base_url = config.phoenix.collector_endpoint.rstrip("/")
        self.logger = logger.bind(component="query_replayer")

    # ------------------------------------------------------------------
    # Reconstruction (no re-execution)
    # ------------------------------------------------------------------

    async def reconstruct(self, trace_id: str) -> ReplayResult:
        """
        Reconstruct query state from a Phoenix trace without re-executing.

        Args:
            trace_id: OTel trace ID (32-char hex string).

        Returns:
            ReplayResult with all captured pipeline state.
        """
        self.logger.info("reconstruct_started", trace_id=trace_id)

        try:
            spans = await self._fetch_spans(trace_id)
            if not spans:
                return ReplayResult(
                    trace_id=trace_id,
                    success=False,
                    error=f"No spans found for trace_id={trace_id}",
                )

            result = self._extract_from_spans(trace_id, spans)
            result.success = True
            self.logger.info(
                "reconstruct_completed",
                trace_id=trace_id,
                query=result.original_query[:80],
                num_chunks=len(result.retrieved_chunks),
            )
            return result

        except Exception as exc:
            self.logger.error("reconstruct_failed", trace_id=trace_id, error=str(exc))
            return ReplayResult(trace_id=trace_id, success=False, error=str(exc))

    # ------------------------------------------------------------------
    # Replay modes
    # ------------------------------------------------------------------

    async def retrieval_replay(
        self,
        trace_id: str,
        retrieval_agent: Any,
    ) -> ReplayResult:
        """
        Re-run retrieval using the query from a trace.

        Reuses the original query (and any rewritten queries captured
        in the trace) but executes a fresh retrieval.

        Args:
            trace_id:        OTel trace ID.
            retrieval_agent: RetrievalAgent instance.

        Returns:
            ReplayResult with original trace data + fresh retrieval results.
        """
        base = await self.reconstruct(trace_id)
        if not base.success:
            return base

        try:
            from packages.shared.types import Query
            from packages.core.context import ExecutionContext

            query = Query(id=trace_id, text=base.original_query)
            context = ExecutionContext()
            result = await retrieval_agent.retrieve(query, context=context)

            base.retrieved_chunks = [
                {"id": getattr(c, "id", ""), "content": getattr(c, "content", "")}
                for c in getattr(result, "chunks", [])
            ]
            base.retrieval_scores = list(getattr(result, "scores", []))
            base.replayed_answer = None
            base.success = True

            self.logger.info(
                "retrieval_replay_completed",
                trace_id=trace_id,
                new_chunks=len(base.retrieved_chunks),
            )
            return base

        except Exception as exc:
            base.success = False
            base.error = str(exc)
            self.logger.error("retrieval_replay_failed", trace_id=trace_id, error=str(exc))
            return base

    async def generation_replay(
        self,
        trace_id: str,
        generation_agent: Any,
    ) -> ReplayResult:
        """
        Re-run generation using the context captured in a trace.

        Reuses retrieved/reranked chunks and context from the original
        trace but generates a fresh answer.

        Args:
            trace_id:         OTel trace ID.
            generation_agent: GenerationAgent instance.

        Returns:
            ReplayResult with original retrieval + fresh answer.
        """
        base = await self.reconstruct(trace_id)
        if not base.success:
            return base

        try:
            from packages.core.context import ExecutionContext

            context = ExecutionContext()
            chunks = base.reranked_chunks or base.retrieved_chunks

            gen_result = await generation_agent.generate(
                query=base.original_query,
                context_chunks=chunks,
                execution_context=context,
            )
            base.replayed_answer = getattr(gen_result, "text", str(gen_result))
            base.success = True

            self.logger.info(
                "generation_replay_completed",
                trace_id=trace_id,
                answer_preview=str(base.replayed_answer)[:120],
            )
            return base

        except Exception as exc:
            base.success = False
            base.error = str(exc)
            self.logger.error("generation_replay_failed", trace_id=trace_id, error=str(exc))
            return base

    async def full_replay(
        self,
        trace_id: str,
        orchestrator: Any,
    ) -> ReplayResult:
        """
        Re-run the full RAG pipeline using the query from a trace.

        Args:
            trace_id:     OTel trace ID.
            orchestrator: GlobalOrchestrator instance.

        Returns:
            ReplayResult with original trace data + full fresh execution.
        """
        base = await self.reconstruct(trace_id)
        if not base.success:
            return base

        try:
            from packages.shared.types import Query
            from packages.core.context import ExecutionContext

            query = Query(id=f"replay_{trace_id}", text=base.original_query)
            context = ExecutionContext()
            agent_result = await orchestrator.execute_query(query, context)

            if agent_result.success:
                base.replayed_answer = str(
                    getattr(agent_result.data, "text", agent_result.data)
                )
                base.success = True
            else:
                base.success = False
                base.error = agent_result.error or "Full replay failed."

            self.logger.info(
                "full_replay_completed",
                trace_id=trace_id,
                success=agent_result.success,
            )
            return base

        except Exception as exc:
            base.success = False
            base.error = str(exc)
            self.logger.error("full_replay_failed", trace_id=trace_id, error=str(exc))
            return base

    # ------------------------------------------------------------------
    # Phoenix API helpers
    # ------------------------------------------------------------------

    async def _fetch_spans(self, trace_id: str) -> list[dict[str, Any]]:
        """
        Fetch all spans for a trace from Phoenix REST API.

        Phoenix exposes spans at /v1/traces/{trace_id}/spans
        Falls back to the GraphQL endpoint if REST is unavailable.
        """
        spans: list[dict[str, Any]] = []

        # Try REST endpoint first
        rest_url = f"{self._base_url}/v1/traces/{trace_id}/spans"
        try:
            async with httpx.AsyncClient(timeout=10.0) as client:
                resp = await client.get(rest_url)
                if resp.status_code == 200:
                    data = resp.json()
                    spans = data.get("data", data) if isinstance(data, dict) else data
                    if spans:
                        return spans
        except Exception as exc:
            self.logger.debug("phoenix_rest_failed", error=str(exc))

        # Try Phoenix GraphQL endpoint
        graphql_url = f"{self._base_url}/graphql"
        query = """
        query GetTrace($traceId: ID!) {
          trace(traceId: $traceId) {
            spans {
              context { traceId spanId }
              name
              startTime
              endTime
              statusCode
              attributes
            }
          }
        }
        """
        try:
            async with httpx.AsyncClient(timeout=10.0) as client:
                resp = await client.post(
                    graphql_url,
                    json={"query": query, "variables": {"traceId": trace_id}},
                    headers={"Content-Type": "application/json"},
                )
                if resp.status_code == 200:
                    data = resp.json()
                    spans = (
                        data.get("data", {})
                        .get("trace", {})
                        .get("spans", [])
                    )
                    return spans
        except Exception as exc:
            self.logger.debug("phoenix_graphql_failed", error=str(exc))

        self.logger.warning(
            "phoenix_spans_not_fetched",
            trace_id=trace_id,
            hint="Phoenix may be offline or trace_id may be invalid.",
        )
        return []

    def _extract_from_spans(
        self, trace_id: str, spans: list[dict[str, Any]]
    ) -> ReplayResult:
        """
        Extract all pipeline state from a list of span dicts.

        Iterates over all spans and merges attributes by key,
        giving precedence to the most-specific (leaf) spans.
        """
        # Flatten all attributes from all spans
        merged: dict[str, Any] = {}
        for span in spans:
            attrs = span.get("attributes", {})
            if isinstance(attrs, str):
                try:
                    attrs = json.loads(attrs)
                except Exception:
                    attrs = {}
            merged.update(attrs)

        # Helper to parse a JSON array field safely
        def _json_list(key: str) -> list[Any]:
            val = merged.get(key, "[]")
            if isinstance(val, list):
                return val
            try:
                parsed = json.loads(val)
                return parsed if isinstance(parsed, list) else []
            except Exception:
                return []

        # Extract retrieval chunks and scores
        raw_chunks = _json_list("rag.retrieval.chunks")
        chunks: list[dict[str, Any]] = []
        for c in raw_chunks:
            if isinstance(c, dict):
                chunks.append(c)
            elif isinstance(c, str):
                chunks.append({"content": c})

        scores_raw = _json_list("rag.retrieval.scores")
        scores = [float(s) for s in scores_raw if s is not None]

        rerank_scores_raw = _json_list("rag.reranker.scores")
        rerank_scores = [float(s) for s in rerank_scores_raw if s is not None]

        # Rewritten queries
        rw_raw = merged.get("rag.query.rewritten_queries", "[]")
        if isinstance(rw_raw, list):
            rewritten = rw_raw
        else:
            try:
                rewritten = json.loads(rw_raw) if rw_raw else []
            except Exception:
                rewritten = []
        
        # Routing decisions
        routing_raw = merged.get("rag.query.routing_decisions", "{}")
        routing_decisions: dict[str, Any] = {}
        if isinstance(routing_raw, dict):
            routing_decisions = routing_raw
        else:
            try:
                routing_decisions = json.loads(routing_raw) if routing_raw else {}
            except Exception:
                routing_decisions = {}

        return ReplayResult(
            trace_id=trace_id,
            original_query=str(merged.get("rag.query.original", merged.get("rag.query.text", ""))),
            rewritten_queries=[str(q) for q in rewritten],
            routing_strategy=str(merged.get("rag.query.retrieval_strategy", "")),
            routing_decisions={
                "retrieval_type": merged.get("rag.retrieval.type", ""),
                "retrieval_strategy": merged.get("rag.retrieval.strategy", ""),
                "top_k": merged.get("rag.retrieval.top_k", ""),
                "retrieval_intent": merged.get("rag.query.retrieval_intent", ""),
                "ambiguity_score": merged.get("rag.query.ambiguity_score", ""),
            },
            retrieved_chunks=chunks,
            retrieval_scores=scores,
            reranked_chunks=chunks,  # reranked = same chunks in new order
            rerank_scores=rerank_scores,
            context_used=str(merged.get("rag.generation.context", "")),
            prompt_used=str(merged.get("rag.llm.prompt.user", "")),
            model=str(merged.get("rag.llm.model", "")),
            original_answer=str(merged.get("rag.generation.response_text", merged.get("rag.llm.response.text", ""))),
            span_attributes=merged,
        )
