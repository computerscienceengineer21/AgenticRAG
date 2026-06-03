"""
Ragas-backed evaluation metrics for the RAG evaluation pipeline.

Provides:
  - ContextPrecisionEvaluator   — are retrieved chunks relevant?
  - ContextRecallEvaluator      — were all relevant chunks retrieved?
  - FaithfulnessRagasEvaluator  — is the answer grounded in context?
  - AnswerCorrectnessEvaluator  — does the answer match ground truth?
  - AnswerRelevanceRagasEvaluator — does the answer address the query?

All evaluators implement BaseEvaluator and can be composed inside
EvaluationPipeline without modification.

Ragas v0.4+ API is used. The evaluators fall back gracefully if ragas
is unavailable.

Ranking-based metrics (non-LLM):
  - RecallAtK           — fraction of relevant chunks in top-K
  - PrecisionAtK        — fraction of top-K chunks that are relevant
  - MRR                 — mean reciprocal rank
  - NDCG                — normalised discounted cumulative gain
"""

from __future__ import annotations

import math
from typing import Any

import structlog

from packages.observability.evaluation.schemas import EvaluationResult, EvaluationSample

logger = structlog.get_logger(__name__)


# ---------------------------------------------------------------------------
# Ranking-based retrieval metrics (no LLM, fully deterministic)
# ---------------------------------------------------------------------------


class RecallAtKEvaluator:
    """
    Recall@K — fraction of relevant chunks in the top-K retrieved set.

    Requires ``ground_truth_chunks`` in EvaluationSample.
    Matching is done by chunk ID or content substring.
    """

    name = "recall_at_k"

    def __init__(self, k: int = 10, threshold: float = 0.5) -> None:
        self._k = k
        self._threshold = threshold

    async def evaluate(self, sample: EvaluationSample) -> EvaluationResult:
        if not sample.ground_truth_chunks:
            return EvaluationResult(
                sample_id=sample.sample_id,
                evaluator_name=self.name,
                score=0.0,
                passed=False,
                explanation="No ground truth chunks provided.",
            )

        top_k = sample.retrieved_chunks[: self._k]
        relevant_ids = set(sample.ground_truth_chunks)

        hits = 0
        for chunk in top_k:
            chunk_id = str(chunk.get("id", ""))
            content = str(chunk.get("content", ""))
            if chunk_id in relevant_ids or any(gt in content for gt in relevant_ids):
                hits += 1

        score = hits / len(relevant_ids) if relevant_ids else 0.0

        return EvaluationResult(
            sample_id=sample.sample_id,
            evaluator_name=self.name,
            score=round(score, 4),
            passed=score >= self._threshold,
            explanation=f"Recall@{self._k}: {hits}/{len(relevant_ids)} relevant chunks in top-{self._k}.",
        )


class PrecisionAtKEvaluator:
    """
    Precision@K — fraction of top-K retrieved chunks that are relevant.

    Requires ``ground_truth_chunks`` in EvaluationSample.
    """

    name = "precision_at_k"

    def __init__(self, k: int = 10, threshold: float = 0.5) -> None:
        self._k = k
        self._threshold = threshold

    async def evaluate(self, sample: EvaluationSample) -> EvaluationResult:
        if not sample.ground_truth_chunks:
            return EvaluationResult(
                sample_id=sample.sample_id,
                evaluator_name=self.name,
                score=0.0,
                passed=False,
                explanation="No ground truth chunks provided.",
            )

        top_k = sample.retrieved_chunks[: self._k]
        if not top_k:
            return EvaluationResult(
                sample_id=sample.sample_id,
                evaluator_name=self.name,
                score=0.0,
                passed=False,
                explanation="No chunks retrieved.",
            )

        relevant_ids = set(sample.ground_truth_chunks)
        hits = 0
        for chunk in top_k:
            chunk_id = str(chunk.get("id", ""))
            content = str(chunk.get("content", ""))
            if chunk_id in relevant_ids or any(gt in content for gt in relevant_ids):
                hits += 1

        score = hits / len(top_k)

        return EvaluationResult(
            sample_id=sample.sample_id,
            evaluator_name=self.name,
            score=round(score, 4),
            passed=score >= self._threshold,
            explanation=f"Precision@{self._k}: {hits}/{len(top_k)} top chunks are relevant.",
        )


class MRREvaluator:
    """
    Mean Reciprocal Rank.

    Returns 1/rank_of_first_relevant_chunk (0 if none found in top-K).
    """

    name = "mrr"

    def __init__(self, k: int = 10, threshold: float = 0.3) -> None:
        self._k = k
        self._threshold = threshold

    async def evaluate(self, sample: EvaluationSample) -> EvaluationResult:
        if not sample.ground_truth_chunks:
            return EvaluationResult(
                sample_id=sample.sample_id,
                evaluator_name=self.name,
                score=0.0,
                passed=False,
                explanation="No ground truth chunks provided.",
            )

        relevant_ids = set(sample.ground_truth_chunks)
        top_k = sample.retrieved_chunks[: self._k]

        for rank, chunk in enumerate(top_k, start=1):
            chunk_id = str(chunk.get("id", ""))
            content = str(chunk.get("content", ""))
            if chunk_id in relevant_ids or any(gt in content for gt in relevant_ids):
                score = 1.0 / rank
                return EvaluationResult(
                    sample_id=sample.sample_id,
                    evaluator_name=self.name,
                    score=round(score, 4),
                    passed=score >= self._threshold,
                    explanation=f"First relevant chunk at rank {rank}. MRR = 1/{rank} = {score:.4f}.",
                )

        return EvaluationResult(
            sample_id=sample.sample_id,
            evaluator_name=self.name,
            score=0.0,
            passed=False,
            explanation=f"No relevant chunk found in top-{self._k}.",
        )


class NDCGEvaluator:
    """
    Normalised Discounted Cumulative Gain @K.

    Rewards relevant chunks ranked higher.
    """

    name = "ndcg"

    def __init__(self, k: int = 10, threshold: float = 0.5) -> None:
        self._k = k
        self._threshold = threshold

    async def evaluate(self, sample: EvaluationSample) -> EvaluationResult:
        if not sample.ground_truth_chunks:
            return EvaluationResult(
                sample_id=sample.sample_id,
                evaluator_name=self.name,
                score=0.0,
                passed=False,
                explanation="No ground truth chunks provided.",
            )

        relevant_ids = set(sample.ground_truth_chunks)
        top_k = sample.retrieved_chunks[: self._k]

        # Compute DCG
        dcg = 0.0
        for rank, chunk in enumerate(top_k, start=1):
            chunk_id = str(chunk.get("id", ""))
            content = str(chunk.get("content", ""))
            is_relevant = chunk_id in relevant_ids or any(
                gt in content for gt in relevant_ids
            )
            if is_relevant:
                dcg += 1.0 / math.log2(rank + 1)

        # Compute ideal DCG (all relevant docs at top)
        ideal_k = min(len(relevant_ids), self._k)
        idcg = sum(1.0 / math.log2(i + 2) for i in range(ideal_k))

        score = (dcg / idcg) if idcg > 0 else 0.0

        return EvaluationResult(
            sample_id=sample.sample_id,
            evaluator_name=self.name,
            score=round(score, 4),
            passed=score >= self._threshold,
            explanation=f"NDCG@{self._k}: DCG={dcg:.4f}, IDCG={idcg:.4f}, NDCG={score:.4f}.",
        )


# ---------------------------------------------------------------------------
# Ragas-backed context metrics (LLM-judge)
# ---------------------------------------------------------------------------


class ContextPrecisionEvaluator:
    """
    Context Precision (via Ragas) — are the retrieved chunks relevant?

    Falls back to a heuristic when Ragas is unavailable.
    """

    name = "context_precision"

    def __init__(self, llm_client: Any | None = None, threshold: float = 0.5) -> None:
        self._llm = llm_client
        self._threshold = threshold
        self._ragas_available = self._check_ragas()

    @staticmethod
    def _check_ragas() -> bool:
        try:
            import ragas  # noqa: F401
            return True
        except ImportError:
            return False

    async def evaluate(self, sample: EvaluationSample) -> EvaluationResult:
        if not sample.retrieved_chunks:
            return EvaluationResult(
                sample_id=sample.sample_id,
                evaluator_name=self.name,
                score=0.0,
                passed=False,
                explanation="No retrieved chunks.",
            )

        if self._ragas_available and self._llm is not None:
            try:
                return await self._evaluate_with_ragas(sample)
            except Exception as exc:
                logger.warning("ragas_context_precision_failed", error=str(exc))

        # Fallback: heuristic — check keyword overlap
        return self._heuristic_evaluate(sample)

    async def _evaluate_with_ragas(self, sample: EvaluationSample) -> EvaluationResult:
        """Use Ragas ContextPrecision metric."""
        from ragas.metrics import context_precision
        from ragas import evaluate
        from datasets import Dataset

        dataset = Dataset.from_dict({
            "question": [sample.query],
            "contexts": [[c.get("content", "") for c in sample.retrieved_chunks[:10]]],
            "answer": [sample.response or ""],
            "ground_truth": [sample.ground_truth_answer or ""],
        })

        result = evaluate(dataset, metrics=[context_precision])
        score = float(result["context_precision"][0])

        return EvaluationResult(
            sample_id=sample.sample_id,
            evaluator_name=self.name,
            score=round(score, 4),
            passed=score >= self._threshold,
            explanation=f"Ragas Context Precision: {score:.4f}",
        )

    def _heuristic_evaluate(self, sample: EvaluationSample) -> EvaluationResult:
        """Keyword overlap heuristic for context precision."""
        query_words = set(sample.query.lower().split())
        relevant_count = 0
        for chunk in sample.retrieved_chunks:
            content_words = set(str(chunk.get("content", "")).lower().split())
            overlap = len(query_words & content_words) / max(len(query_words), 1)
            if overlap > 0.1:
                relevant_count += 1

        score = relevant_count / len(sample.retrieved_chunks)
        return EvaluationResult(
            sample_id=sample.sample_id,
            evaluator_name=self.name,
            score=round(score, 4),
            passed=score >= self._threshold,
            explanation=f"Heuristic context precision (keyword overlap): {score:.4f}",
        )


class ContextRecallEvaluator:
    """
    Context Recall (via Ragas) — were all relevant facts retrieved?

    Requires ``ground_truth_answer`` in EvaluationSample.
    """

    name = "context_recall"

    def __init__(self, llm_client: Any | None = None, threshold: float = 0.5) -> None:
        self._llm = llm_client
        self._threshold = threshold
        self._ragas_available = ContextPrecisionEvaluator._check_ragas()

    async def evaluate(self, sample: EvaluationSample) -> EvaluationResult:
        if not sample.ground_truth_answer:
            return EvaluationResult(
                sample_id=sample.sample_id,
                evaluator_name=self.name,
                score=0.0,
                passed=False,
                explanation="Ground truth answer required for context recall.",
            )

        if self._ragas_available and self._llm is not None:
            try:
                return await self._evaluate_with_ragas(sample)
            except Exception as exc:
                logger.warning("ragas_context_recall_failed", error=str(exc))

        return self._heuristic_evaluate(sample)

    async def _evaluate_with_ragas(self, sample: EvaluationSample) -> EvaluationResult:
        from ragas.metrics import context_recall
        from ragas import evaluate
        from datasets import Dataset

        dataset = Dataset.from_dict({
            "question": [sample.query],
            "contexts": [[c.get("content", "") for c in sample.retrieved_chunks[:10]]],
            "answer": [sample.response or ""],
            "ground_truth": [sample.ground_truth_answer],
        })

        result = evaluate(dataset, metrics=[context_recall])
        score = float(result["context_recall"][0])

        return EvaluationResult(
            sample_id=sample.sample_id,
            evaluator_name=self.name,
            score=round(score, 4),
            passed=score >= self._threshold,
            explanation=f"Ragas Context Recall: {score:.4f}",
        )

    def _heuristic_evaluate(self, sample: EvaluationSample) -> EvaluationResult:
        gt_words = set((sample.ground_truth_answer or "").lower().split())
        if not gt_words:
            return EvaluationResult(
                sample_id=sample.sample_id,
                evaluator_name=self.name,
                score=0.0,
                passed=False,
                explanation="Empty ground truth.",
            )

        all_context_words: set[str] = set()
        for chunk in sample.retrieved_chunks:
            all_context_words.update(str(chunk.get("content", "")).lower().split())

        covered = len(gt_words & all_context_words) / len(gt_words)
        return EvaluationResult(
            sample_id=sample.sample_id,
            evaluator_name=self.name,
            score=round(covered, 4),
            passed=covered >= self._threshold,
            explanation=f"Heuristic context recall (word coverage): {covered:.4f}",
        )


class GroundednessEvaluator:
    """
    Groundedness check — are answer claims supported by context?

    Alias for HallucinationEvaluator with Ragas backend when available.
    """

    name = "groundedness"

    def __init__(self, llm_client: Any | None = None, threshold: float = 0.7) -> None:
        self._llm = llm_client
        self._threshold = threshold
        self._ragas_available = ContextPrecisionEvaluator._check_ragas()

    async def evaluate(self, sample: EvaluationSample) -> EvaluationResult:
        if not sample.response or not sample.context_used:
            return EvaluationResult(
                sample_id=sample.sample_id,
                evaluator_name=self.name,
                score=0.0,
                passed=False,
                explanation="Response or context missing.",
            )

        if self._ragas_available and self._llm is not None:
            try:
                return await self._evaluate_with_ragas(sample)
            except Exception as exc:
                logger.warning("ragas_faithfulness_failed", error=str(exc))

        # Word overlap heuristic
        response_words = set(sample.response.lower().split())
        context_words = set(sample.context_used.lower().split())
        overlap = len(response_words & context_words) / max(len(response_words), 1)

        return EvaluationResult(
            sample_id=sample.sample_id,
            evaluator_name=self.name,
            score=round(overlap, 4),
            passed=overlap >= self._threshold,
            explanation=f"Heuristic groundedness (word overlap): {overlap:.4f}",
        )

    async def _evaluate_with_ragas(self, sample: EvaluationSample) -> EvaluationResult:
        from ragas.metrics import faithfulness
        from ragas import evaluate
        from datasets import Dataset

        dataset = Dataset.from_dict({
            "question": [sample.query],
            "contexts": [[c.get("content", "") for c in sample.retrieved_chunks[:10]]],
            "answer": [sample.response],
        })

        result = evaluate(dataset, metrics=[faithfulness])
        score = float(result["faithfulness"][0])

        return EvaluationResult(
            sample_id=sample.sample_id,
            evaluator_name=self.name,
            score=round(score, 4),
            passed=score >= self._threshold,
            explanation=f"Ragas Faithfulness (groundedness): {score:.4f}",
        )
