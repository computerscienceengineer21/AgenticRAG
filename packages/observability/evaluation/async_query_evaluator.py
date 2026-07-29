"""Async per-query evaluation for live RAG responses."""

from __future__ import annotations

import asyncio
from typing import Any

import structlog
from opentelemetry import trace as otel_trace

from packages.observability.attributes import SpanAttributes
from packages.observability.config import ObservabilityConfig
from packages.observability.evaluation.ragas_evaluators import (
    AnswerRelevanceEvaluator,
    ContextPrecisionEvaluator,
    GroundednessEvaluator,
    ContextUtilizationEvaluator,
    build_ragas_hf_embeddings,
    build_ragas_ollama_llm,
)
from packages.observability.evaluation.schemas import EvaluationResult, EvaluationSample
from packages.observability.manager import ObservabilityManager

logger = structlog.get_logger(__name__)


class AsyncQueryEvaluator:
    """Schedules non-blocking RAGAS evaluation for live query traffic."""

    def __init__(
        self,
        obs_manager: ObservabilityManager,
        obs_config: ObservabilityConfig,
    ) -> None:
        self._manager = obs_manager
        self._config = obs_config
        self._eval_config = obs_config.evaluation
        self._enabled = bool(self._eval_config.async_per_query_enabled)
        self._semaphore = asyncio.Semaphore(
            max(1, int(self._eval_config.per_query_concurrency))
        )
        self._judge_client: Any | None = None
        self._judge_client_error: str | None = None
        self._embeddings_client: Any | None = None
        self._embeddings_error: str | None = None
        self.logger = logger.bind(component="async_query_evaluator")

    @property
    def enabled(self) -> bool:
        """Whether async per-query evaluation is enabled."""
        return self._enabled

    def schedule(
        self,
        *,
        query_id: str,
        request_id: str | None,
        response_id: str | None,
        payload: dict[str, Any] | None,
    ) -> bool:
        """Schedule evaluation work without blocking the response path."""
        if not self._enabled:
            return False

        sample = self._build_sample(
            query_id=query_id,
            request_id=request_id,
            response_id=response_id,
            payload=payload or {},
        )
        if sample is None:
            self.logger.debug("async_query_eval_skipped_missing_payload", query_id=query_id)
            return False

        try:
            asyncio.create_task(
                self._run(sample),
                name=f"async-query-eval:{query_id}",
            )
            return True
        except RuntimeError as exc:
            self.logger.warning(
                "async_query_eval_schedule_failed",
                query_id=query_id,
                error=str(exc),
            )
            return False

    def _build_sample(
        self,
        *,
        query_id: str,
        request_id: str | None,
        response_id: str | None,
        payload: dict[str, Any],
    ) -> EvaluationSample | None:
        query_text = str(payload.get("query") or "").strip()
        response_text = str(payload.get("response") or "").strip()
        if not query_text or not response_text:
            return None

        retrieved_chunks = list(payload.get("reranked_chunks") or payload.get("retrieved_chunks") or [])
        context_used = str(payload.get("context_used") or "").strip()
        if not context_used and retrieved_chunks:
            context_used = "\n\n".join(
                str(chunk.get("content") or "").strip()
                for chunk in retrieved_chunks
                if str(chunk.get("content") or "").strip()
            )

        trace_id = self._current_trace_id()
        return EvaluationSample(
            trace_id=trace_id,
            request_id=request_id,
            query=query_text,
            rewritten_queries=list(payload.get("rewritten_queries") or []),
            retrieved_chunks=list(payload.get("retrieved_chunks") or []),
            retrieval_scores=list(payload.get("retrieval_scores") or []),
            reranked_chunks=list(payload.get("reranked_chunks") or []),
            rerank_scores=list(payload.get("rerank_scores") or []),
            context_used=context_used,
            response=response_text,
            citations=list(payload.get("citations") or []),
            metadata={
                "query_id": query_id,
                "response_id": response_id or "",
                "corpus_id": payload.get("corpus_id"),
                "document_ids": list(payload.get("document_ids") or []),
            },
        )

    async def _run(self, sample: EvaluationSample) -> None:
        async with self._semaphore:
            query_id = str(sample.metadata.get("query_id") or "")
            evaluators = self._build_evaluators()
            if not evaluators:
                self.logger.warning("async_query_eval_no_evaluators", query_id=query_id)
                return

            results: list[EvaluationResult] = []
            for evaluator in evaluators:
                result = await self._run_evaluator(sample, evaluator)
                results.append(result)

            await self._emit_summary_span(sample, results)

    def _build_evaluators(self) -> list[Any]:
        llm_client = self._build_judge_client()
        embeddings_client = self._build_embeddings_client()
        aliases = {
            "retrieval_relevance": "context_utilization",
            "hallucination": "groundedness",
            "faithfulness": "groundedness",
        }
        factories = {
            "context_utilization": lambda: ContextUtilizationEvaluator(
                llm_client=llm_client,
                setup_error=self._judge_client_error,
            ),
            "context_precision": lambda: ContextPrecisionEvaluator(
                llm_client=llm_client,
                setup_error=self._judge_client_error,
            ),
            "groundedness": lambda: GroundednessEvaluator(
                llm_client=llm_client,
                setup_error=self._judge_client_error,
            ),
            "answer_relevance": lambda: AnswerRelevanceEvaluator(
                llm_client=llm_client,
                embeddings_client=embeddings_client,
                setup_error=self._first_error(self._judge_client_error, self._embeddings_error),
            ),
        }

        evaluators: list[Any] = []
        seen: set[str] = set()
        for raw_name in self._eval_config.per_query_evaluators:
            name = aliases.get(str(raw_name).strip().lower(), str(raw_name).strip().lower())
            factory = factories.get(name)
            if factory is None:
                self.logger.warning("async_query_eval_unknown_evaluator", evaluator=raw_name)
                continue
            if name in seen:
                continue
            evaluators.append(factory())
            seen.add(name)
        return evaluators

    def _build_judge_client(self) -> Any | None:
        if self._judge_client is not None or self._judge_client_error is not None:
            return self._judge_client

        provider = str(self._eval_config.judge_provider).lower()
        if provider != "ollama":
            self._judge_client_error = (
                f"Unsupported RAGAS judge provider '{self._eval_config.judge_provider}'."
            )
            self.logger.warning(
                "async_query_eval_unsupported_provider",
                provider=provider,
            )
            return None

        try:
            self._judge_client = build_ragas_ollama_llm(
                model=self._eval_config.judge_model,
                base_url=self._eval_config.judge_base_url,
                timeout_seconds=self._eval_config.judge_timeout_seconds,
            )
        except Exception as exc:
            self._judge_client_error = str(exc)
            self.logger.warning("async_query_eval_judge_init_failed", error=str(exc))
            return None
        return self._judge_client

    def _build_embeddings_client(self) -> Any | None:
        if self._embeddings_client is not None or self._embeddings_error is not None:
            return self._embeddings_client

        model_name = str(self._eval_config.judge_embedding_model or "").strip()
        if not model_name:
            self._embeddings_error = "RAGAS embeddings model is not configured."
            return None

        try:
            self._embeddings_client = build_ragas_hf_embeddings(model_name)
        except Exception as exc:
            self._embeddings_error = str(exc)
            self.logger.warning("async_query_eval_embeddings_init_failed", error=str(exc))
            return None
        return self._embeddings_client

    async def _run_evaluator(self, sample: EvaluationSample, evaluator: Any) -> EvaluationResult:
        with self._manager.trace_evaluation(eval_type=evaluator.name) as sb:
            sb.set(SpanAttributes.REQUEST_ID, sample.request_id or "")
            sb.set(SpanAttributes.TRACE_TYPE, "evaluation")
            sb.set(SpanAttributes.RAG_QUERY_TEXT, sample.query)
            sb.set(SpanAttributes.GENERATION_RESPONSE_TEXT, sample.response)
            sb.set(SpanAttributes.RETRIEVAL_NUM_RESULTS, len(sample.retrieved_chunks))
            if sample.trace_id:
                sb.set("rag.eval.trace_id", sample.trace_id)
            if sample.metadata.get("query_id"):
                sb.set("rag.eval.query_id", str(sample.metadata["query_id"]))
            if sample.metadata.get("response_id"):
                sb.set("rag.eval.response_id", str(sample.metadata["response_id"]))

            try:
                result = await evaluator.evaluate(sample)
            except Exception as exc:
                sb.set(SpanAttributes.EVAL_ERROR, str(exc))
                sb.set_error(exc)
                return EvaluationResult(
                    sample_id=sample.sample_id,
                    evaluator_name=evaluator.name,
                    score=None,
                    passed=False,
                    explanation=f"Evaluation failed: {exc}",
                    metadata={"error": str(exc)},
                )

            sb.set("rag.eval.passed", result.passed)
            if result.score is not None:
                sb.set(SpanAttributes.EVAL_SCORE, result.score)
            if result.explanation:
                sb.set("rag.eval.explanation", result.explanation)
            error_message = str(result.metadata.get("error") or "").strip()
            if error_message:
                sb.set(SpanAttributes.EVAL_ERROR, error_message)

            if result.evaluator_name in {"context_utilization", "context_precision"} and result.score is not None:
                sb.set(SpanAttributes.EVAL_CONTEXT_UTILIZATION_SCORE, result.score)
            elif result.evaluator_name == "groundedness" and result.score is not None:
                sb.set(SpanAttributes.EVAL_FAITHFULNESS_SCORE, result.score)
            elif result.evaluator_name == "answer_relevance" and result.score is not None:
                sb.set(SpanAttributes.EVAL_ANSWER_RELEVANCY_SCORE, result.score)

            return result

    async def _emit_summary_span(
        self,
        sample: EvaluationSample,
        results: list[EvaluationResult],
    ) -> None:
        raw_metrics = {
            result.evaluator_name: (
                round(float(result.score), 4) if result.score is not None else None
            )
            for result in results
        }
        metrics = {
            "context_utilization_score": raw_metrics.get(
                "context_utilization",
                raw_metrics.get("context_precision"),
            ),
            "faithfulness_score": raw_metrics.get("groundedness"),
            "answer_relevancy_score": raw_metrics.get("answer_relevance"),
        }
        errors = {
            result.evaluator_name: str(result.metadata.get("error") or "").strip()
            for result in results
            if str(result.metadata.get("error") or "").strip()
        }
        valid_scores = [score for score in metrics.values() if score is not None]
        overall = (
            round(sum(valid_scores) / len(valid_scores), 4)
            if valid_scores and not errors
            else None
        )

        with self._manager.trace_evaluation(eval_type="async_query_eval_summary") as sb:
            sb.set(SpanAttributes.REQUEST_ID, sample.request_id or "")
            sb.set(SpanAttributes.TRACE_TYPE, "evaluation")
            sb.set(SpanAttributes.RAG_QUERY_TEXT, sample.query)
            if overall is not None:
                sb.set(SpanAttributes.EVAL_OVERALL_QUERY_QUALITY_SCORE, overall)
            sb.set_json(SpanAttributes.EVAL_METRICS, metrics)
            if metrics["context_utilization_score"] is not None:
                sb.set(
                    SpanAttributes.EVAL_CONTEXT_UTILIZATION_SCORE,
                    metrics["context_utilization_score"],
                )
            if metrics["faithfulness_score"] is not None:
                sb.set(
                    SpanAttributes.EVAL_FAITHFULNESS_SCORE,
                    metrics["faithfulness_score"],
                )
            if metrics["answer_relevancy_score"] is not None:
                sb.set(
                    SpanAttributes.EVAL_ANSWER_RELEVANCY_SCORE,
                    metrics["answer_relevancy_score"],
                )
            if errors:
                sb.set_json("rag.eval.metric_errors", errors)
                sb.set(SpanAttributes.EVAL_ERROR, "; ".join(errors.values()))
            if sample.trace_id:
                sb.set("rag.eval.trace_id", sample.trace_id)
            if sample.metadata.get("query_id"):
                sb.set("rag.eval.query_id", str(sample.metadata["query_id"]))

        if overall is not None:
            await self._manager.metrics.record_gauge(
                "rag.eval.overall_query_quality_score",
                overall,
                {"model": self._eval_config.judge_model},
            )

    @staticmethod
    def _first_error(*errors: str | None) -> str | None:
        for error in errors:
            if error:
                return error
        return None

    @staticmethod
    def _current_trace_id() -> str | None:
        span = otel_trace.get_current_span()
        if span is None:
            return None
        span_context = span.get_span_context()
        if not span_context or not span_context.is_valid:
            return None
        return f"{span_context.trace_id:032x}"
