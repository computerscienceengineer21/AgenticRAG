"""
Evaluation interfaces and base implementations.

All evaluators follow the same interface:
  - Accept an EvaluationSample
  - Return an EvaluationResult with a score in [0, 1]
  - Are independently testable
  - Are async-first

Concrete implementations use LLM-as-judge or heuristic scoring.
The base class provides the interface contract.
"""

from __future__ import annotations

import json
from abc import ABC, abstractmethod
from typing import Any

import structlog

from packages.observability.evaluation.prompts import (
    ANSWER_RELEVANCE_PROMPT,
    FAITHFULNESS_PROMPT,
    HALLUCINATION_PROMPT,
    RETRIEVAL_RELEVANCE_PROMPT,
)
from packages.observability.evaluation.schemas import EvaluationResult, EvaluationSample

logger = structlog.get_logger(__name__)


class BaseEvaluator(ABC):
    """
    Abstract base class for all RAG evaluators.

    Evaluators assess one dimension of RAG quality per sample.
    They are composable — run multiple evaluators in an EvaluationPipeline.
    """

    name: str  # Must be set by subclasses

    @abstractmethod
    async def evaluate(self, sample: EvaluationSample) -> EvaluationResult:
        """
        Evaluate a single sample.

        Args:
            sample: Evaluation sample with query, context, response, etc.

        Returns:
            EvaluationResult with score in [0, 1].
        """
        raise NotImplementedError

    async def _call_llm_json(self, prompt: str, llm_client: Any) -> dict[str, Any]:
        """ Helper to call LLM and parse JSON response. """
        if llm_client is None:
            raise ValueError("LLM client is required for LLM-as-judge evaluators.")

        try:
            # Assume llm_client has a .complete or similar method
            if hasattr(llm_client, "complete"):
                response = await llm_client.complete(prompt=prompt)
                content = getattr(response, "content", str(response))
            elif hasattr(llm_client, "execute"):
                # Strategy-like interface
                response = await llm_client.execute(prompt)
                content = getattr(response, "data", str(response))
            else:
                # Fallback for other potential clients
                content = await llm_client(prompt)

            # Extract JSON from response
            start = str(content).find("{")
            end = str(content).rfind("}") + 1
            if start != -1 and end != -1:
                return json.loads(content[start:end])

            return json.loads(content)
        except Exception as exc:
            logger.error("llm_eval_call_failed", error=str(exc))
            raise

    async def evaluate_batch(
        self,
        samples: list[EvaluationSample],
    ) -> list[EvaluationResult]:
        """
        Evaluate a batch of samples.

        Default: sequential evaluation. Override for parallel execution.

        Args:
            samples: List of evaluation samples.

        Returns:
            List of EvaluationResult objects.
        """
        results = []
        for sample in samples:
            try:
                result = await self.evaluate(sample)
                results.append(result)
            except Exception as exc:
                logger.error(
                    "evaluator_sample_failed",
                    evaluator=self.name,
                    sample_id=str(sample.sample_id),
                    error=str(exc),
                )
                # Return a failed result rather than crashing the batch
                results.append(
                    EvaluationResult(
                        sample_id=sample.sample_id,
                        evaluator_name=self.name,
                        score=0.0,
                        passed=False,
                        explanation=f"Evaluation failed: {exc}",
                    )
                )
        return results

    def __repr__(self) -> str:
        return f"{self.__class__.__name__}(name={self.name!r})"


class RetrievalRelevanceEvaluator(BaseEvaluator):
    """
    Evaluates whether retrieved chunks are relevant to the query.

    Scoring:
      - 1.0: All retrieved chunks are highly relevant
      - 0.5: Some chunks are relevant
      - 0.0: No chunks are relevant
    """

    name = "retrieval_relevance"

    def __init__(
        self,
        llm_client: Any | None = None,
        threshold: float = 0.5,
    ) -> None:
        self._llm = llm_client
        self._threshold = threshold

    async def evaluate(self, sample: EvaluationSample) -> EvaluationResult:
        """Evaluate retrieval relevance using LLM-as-judge."""
        if not sample.retrieved_chunks:
            return EvaluationResult(
                sample_id=sample.sample_id,
                evaluator_name=self.name,
                score=None,
                passed=False,
                explanation="No chunks retrieved.",
                metadata={"error": "No chunks retrieved."},
            )

        if self._llm is None:
            return EvaluationResult(
                sample_id=sample.sample_id,
                evaluator_name=self.name,
                score=None,
                passed=False,
                explanation="LLM client is required for retrieval relevance evaluation.",
                metadata={"error": "LLM client is required for retrieval relevance evaluation."},
            )

        context_text = "\n\n".join([
            f"Chunk {i}:\n{c.get('content', '')}"
            for i, c in enumerate(sample.retrieved_chunks[:10])
        ])

        prompt = RETRIEVAL_RELEVANCE_PROMPT.format(
            query=sample.query,
            context=context_text
        )

        try:
            res = await self._call_llm_json(prompt, self._llm)
            score = float(res.get("overall_relevance_score", 0.0))
            return EvaluationResult(
                sample_id=sample.sample_id,
                evaluator_name=self.name,
                score=score,
                passed=score >= self._threshold,
                explanation=res.get("explanation", ""),
            )
        except Exception as exc:
            return EvaluationResult(
                sample_id=sample.sample_id,
                evaluator_name=self.name,
                score=None,
                passed=False,
                explanation=f"LLM Evaluation failed: {exc}",
                metadata={"error": f"LLM Evaluation failed: {exc}"},
            )


class HallucinationEvaluator(BaseEvaluator):
    """
    Detects hallucinations in the generated response.

    Checks whether claims in the response are grounded in the
    retrieved context.
    """

    name = "hallucination"

    def __init__(
        self,
        llm_client: Any | None = None,
        threshold: float = 0.7,
    ) -> None:
        self._llm = llm_client
        self._threshold = threshold

    async def evaluate(self, sample: EvaluationSample) -> EvaluationResult:
        """Evaluate hallucination using LLM-as-judge."""
        if not sample.response:
            return EvaluationResult(
                sample_id=sample.sample_id,
                evaluator_name=self.name,
                score=None,
                passed=False,
                explanation="No response to evaluate.",
                metadata={"error": "No response to evaluate."},
            )

        if not sample.context_used:
            return EvaluationResult(
                sample_id=sample.sample_id,
                evaluator_name=self.name,
                score=None,
                passed=False,
                explanation="No context available for grounding check.",
                metadata={"error": "No context available for grounding check."},
            )

        if self._llm is None:
            return EvaluationResult(
                sample_id=sample.sample_id,
                evaluator_name=self.name,
                score=None,
                passed=False,
                explanation="LLM client is required for groundedness evaluation.",
                metadata={"error": "LLM client is required for groundedness evaluation."},
            )

        prompt = HALLUCINATION_PROMPT.format(
            context=sample.context_used,
            response=sample.response
        )

        try:
            res = await self._call_llm_json(prompt, self._llm)
            score = float(res.get("groundedness_score", 0.0))
            return EvaluationResult(
                sample_id=sample.sample_id,
                evaluator_name=self.name,
                score=score,
                passed=score >= self._threshold,
                explanation=res.get("explanation", ""),
            )
        except Exception as exc:
            return EvaluationResult(
                sample_id=sample.sample_id,
                evaluator_name=self.name,
                score=None,
                passed=False,
                explanation=f"LLM Evaluation failed: {exc}",
                metadata={"error": f"LLM Evaluation failed: {exc}"},
            )


class FaithfulnessEvaluator(BaseEvaluator):
    """
    Evaluates whether the response is faithful to the retrieved context.
    """

    name = "faithfulness"

    def __init__(
        self,
        llm_client: Any | None = None,
        threshold: float = 0.7,
    ) -> None:
        self._llm = llm_client
        self._threshold = threshold

    async def evaluate(self, sample: EvaluationSample) -> EvaluationResult:
        """Evaluate faithfulness using LLM-as-judge."""
        if self._llm is None:
            return EvaluationResult(
                sample_id=sample.sample_id,
                evaluator_name=self.name,
                score=None,
                passed=False,
                explanation="LLM client is required for faithfulness evaluation.",
                metadata={"error": "LLM client is required for faithfulness evaluation."},
            )

        prompt = FAITHFULNESS_PROMPT.format(
            context=sample.context_used,
            response=sample.response
        )

        try:
            res = await self._call_llm_json(prompt, self._llm)
            score = float(res.get("faithfulness_score", 0.0))
            return EvaluationResult(
                sample_id=sample.sample_id,
                evaluator_name=self.name,
                score=score,
                passed=score >= self._threshold,
                explanation=res.get("explanation", ""),
            )
        except Exception as exc:
            return EvaluationResult(
                sample_id=sample.sample_id,
                evaluator_name=self.name,
                score=None,
                passed=False,
                explanation=f"LLM Evaluation failed: {exc}",
                metadata={"error": f"LLM Evaluation failed: {exc}"},
            )


class AnswerRelevanceEvaluator(BaseEvaluator):
    """
    Evaluates whether the response answers the original query.
    """

    name = "answer_relevance"

    def __init__(
        self,
        llm_client: Any | None = None,
        threshold: float = 0.6,
    ) -> None:
        self._llm = llm_client
        self._threshold = threshold

    async def evaluate(self, sample: EvaluationSample) -> EvaluationResult:
        """Evaluate answer relevance using LLM-as-judge."""
        if self._llm is None:
            return EvaluationResult(
                sample_id=sample.sample_id,
                evaluator_name=self.name,
                score=None,
                passed=False,
                explanation="LLM client is required for answer relevance evaluation.",
                metadata={"error": "LLM client is required for answer relevance evaluation."},
            )

        prompt = ANSWER_RELEVANCE_PROMPT.format(
            query=sample.query,
            response=sample.response
        )

        try:
            res = await self._call_llm_json(prompt, self._llm)
            score = float(res.get("answer_relevance_score", 0.0))
            return EvaluationResult(
                sample_id=sample.sample_id,
                evaluator_name=self.name,
                score=score,
                passed=score >= self._threshold,
                explanation=res.get("explanation", ""),
            )
        except Exception as exc:
            return EvaluationResult(
                sample_id=sample.sample_id,
                evaluator_name=self.name,
                score=None,
                passed=False,
                explanation=f"LLM Evaluation failed: {exc}",
                metadata={"error": f"LLM Evaluation failed: {exc}"},
            )


class QueryRewriteQualityEvaluator(BaseEvaluator):
    """
    Evaluates the quality of query rewrites from QueryTransformAgent.
    """

    name = "query_rewrite_quality"

    def __init__(
        self,
        llm_client: Any | None = None,
        threshold: float = 0.6,
    ) -> None:
        self._llm = llm_client
        self._threshold = threshold

    async def evaluate(self, sample: EvaluationSample) -> EvaluationResult:
        """Evaluate query rewrite quality."""
        if not sample.rewritten_queries:
            return EvaluationResult(
                sample_id=sample.sample_id,
                evaluator_name=self.name,
                score=0.0,
                passed=False,
                explanation="No rewritten queries to evaluate.",
            )

        # Heuristic: more diverse rewrites = higher score
        unique_rewrites = len(set(sample.rewritten_queries))
        score = min(1.0, unique_rewrites / max(len(sample.rewritten_queries), 1))

        return EvaluationResult(
            sample_id=sample.sample_id,
            evaluator_name=self.name,
            score=score,
            passed=score >= self._threshold,
            explanation=f"{unique_rewrites} unique rewrites out of {len(sample.rewritten_queries)}.",
        )
