"""
Strict Ragas-backed evaluation metrics for the RAG evaluation pipeline.

These evaluators do not fall back to heuristics or placeholder scores.
If Ragas, the judge model, or required inputs are unavailable, the
result is returned as a failed evaluation with a null score.

Ranking-based metrics remain deterministic and do not require Ragas.
"""

from __future__ import annotations

import math
from typing import Any

import structlog

from packages.observability.evaluation.schemas import EvaluationResult, EvaluationSample

logger = structlog.get_logger(__name__)


class RagasConfigurationError(RuntimeError):
    """Raised when the Ragas runtime cannot be configured."""


def _error_result(
    sample: EvaluationSample,
    evaluator_name: str,
    message: str,
) -> EvaluationResult:
    return EvaluationResult(
        sample_id=sample.sample_id,
        evaluator_name=evaluator_name,
        score=None,
        passed=False,
        explanation=message,
        metadata={"error": message},
    )


def _normalise_score(raw_score: Any) -> float | None:
    try:
        score = float(raw_score)
    except (TypeError, ValueError):
        return None

    if math.isnan(score) or math.isinf(score):
        return None

    return max(0.0, min(1.0, score))


def build_ragas_ollama_llm(
    *,
    model: str,
    base_url: str,
    timeout_seconds: float,
) -> Any:
    """Build a Ragas-compatible Ollama judge model."""
    try:
        from langchain_community.llms.ollama import Ollama
        from ragas.llms.base import LangchainLLMWrapper
    except Exception as exc:
        raise RagasConfigurationError(
            f"Unable to initialise the Ragas LLM wrapper: {exc}"
        ) from exc

    try:
        llm = Ollama(
            model=model,
            base_url=base_url,
            temperature=0.0,
            num_predict=512,
            timeout=int(timeout_seconds),
        )
        return LangchainLLMWrapper(llm)
    except Exception as exc:
        raise RagasConfigurationError(
            f"Unable to configure the Ragas Ollama judge model '{model}': {exc}"
        ) from exc


def build_ragas_hf_embeddings(model_name: str) -> Any:
    """Build a Ragas-compatible embedding model for answer relevancy."""
    try:
        from langchain_community.embeddings.huggingface import HuggingFaceEmbeddings
        from ragas.embeddings import LangchainEmbeddingsWrapper
    except Exception as exc:
        raise RagasConfigurationError(
            f"Unable to initialise the Ragas embeddings wrapper: {exc}"
        ) from exc

    try:
        embeddings = HuggingFaceEmbeddings(
            model_name=model_name,
            model_kwargs={"local_files_only": True},
        )
        return LangchainEmbeddingsWrapper(embeddings)
    except Exception as exc:
        raise RagasConfigurationError(
            f"Unable to configure the Ragas embeddings model '{model_name}': {exc}"
        ) from exc


# ---------------------------------------------------------------------------
# Ranking-based retrieval metrics (no LLM, fully deterministic)
# ---------------------------------------------------------------------------


class RecallAtKEvaluator:
    """Recall@K — fraction of relevant chunks in the top-K retrieved set."""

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
    """Precision@K — fraction of top-K retrieved chunks that are relevant."""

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
    """Mean Reciprocal Rank."""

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
    """Normalised Discounted Cumulative Gain @K."""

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

        dcg = 0.0
        for rank, chunk in enumerate(top_k, start=1):
            chunk_id = str(chunk.get("id", ""))
            content = str(chunk.get("content", ""))
            is_relevant = chunk_id in relevant_ids or any(
                gt in content for gt in relevant_ids
            )
            if is_relevant:
                dcg += 1.0 / math.log2(rank + 1)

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


class _BaseRagasEvaluator:
    """Shared strict Ragas evaluation behavior."""

    name: str

    def __init__(
        self,
        *,
        llm_client: Any | None = None,
        embeddings_client: Any | None = None,
        threshold: float,
        setup_error: str | None = None,
    ) -> None:
        self._llm = llm_client
        self._embeddings = embeddings_client
        self._threshold = threshold
        self._setup_error = setup_error

    def _guard_common(self) -> str | None:
        if self._setup_error:
            return self._setup_error
        if self._llm is None:
            return "RAGAS judge model is unavailable."
        return None

    @staticmethod
    def _load_ragas_modules() -> tuple[Any, Any]:
        try:
            from datasets import Dataset
            from ragas import aevaluate
        except Exception as exc:
            raise RagasConfigurationError(
                f"RAGAS dependencies are unavailable: {exc}"
            ) from exc
        return aevaluate, Dataset


class ContextPrecisionEvaluator(_BaseRagasEvaluator):
    """Context Precision (via Ragas) — are the retrieved chunks relevant?"""

    name = "context_precision"

    def __init__(
        self,
        llm_client: Any | None = None,
        threshold: float = 0.5,
        setup_error: str | None = None,
    ) -> None:
        super().__init__(
            llm_client=llm_client,
            threshold=threshold,
            setup_error=setup_error,
        )

    async def evaluate(self, sample: EvaluationSample) -> EvaluationResult:
        if not sample.retrieved_chunks:
            return _error_result(sample, self.name, "No retrieved chunks.")

        error = self._guard_common()
        if error is not None:
            return _error_result(sample, self.name, error)

        try:
            from ragas.metrics._context_precision import ContextPrecision

            aevaluate, Dataset = self._load_ragas_modules()
            dataset = Dataset.from_dict({
                "question": [sample.query],
                "contexts": [[c.get("content", "") for c in sample.retrieved_chunks[:10]]],
                "answer": [sample.response or ""],
                "ground_truth": [sample.ground_truth_answer or ""],
            })
            metric = ContextPrecision(llm=self._llm)
            result = await aevaluate(
                dataset,
                metrics=[metric],
                llm=self._llm,
                show_progress=False,
                raise_exceptions=True,
            )
            score = _normalise_score(result.scores[0].get("context_precision"))
            if score is None:
                return _error_result(
                    sample,
                    self.name,
                    "RAGAS returned a null/invalid context precision score.",
                )
            return EvaluationResult(
                sample_id=sample.sample_id,
                evaluator_name=self.name,
                score=round(score, 4),
                passed=score >= self._threshold,
                explanation=f"RAGAS context precision: {score:.4f}",
            )
        except Exception as exc:
            logger.warning("ragas_context_precision_failed", error=str(exc))
            return _error_result(sample, self.name, f"RAGAS context precision failed: {exc}")


class ContextUtilizationEvaluator(_BaseRagasEvaluator):
    """Context Utilization (via Ragas) for no-reference live retrieval relevance."""

    name = "context_utilization"

    def __init__(
        self,
        llm_client: Any | None = None,
        threshold: float = 0.5,
        setup_error: str | None = None,
    ) -> None:
        super().__init__(
            llm_client=llm_client,
            threshold=threshold,
            setup_error=setup_error,
        )

    async def evaluate(self, sample: EvaluationSample) -> EvaluationResult:
        if not sample.retrieved_chunks:
            return _error_result(sample, self.name, "No retrieved chunks.")

        error = self._guard_common()
        if error is not None:
            return _error_result(sample, self.name, error)

        try:
            from ragas.metrics._context_precision import ContextUtilization

            aevaluate, Dataset = self._load_ragas_modules()
            dataset = Dataset.from_dict({
                "question": [sample.query],
                "contexts": [[c.get("content", "") for c in sample.retrieved_chunks[:10]]],
                "answer": [sample.response or ""],
            })
            metric = ContextUtilization(llm=self._llm)
            result = await aevaluate(
                dataset,
                metrics=[metric],
                llm=self._llm,
                show_progress=False,
                raise_exceptions=True,
            )
            score = _normalise_score(result.scores[0].get("context_utilization"))
            if score is None:
                return _error_result(
                    sample,
                    self.name,
                    "RAGAS returned a null/invalid context utilization score.",
                )
            return EvaluationResult(
                sample_id=sample.sample_id,
                evaluator_name=self.name,
                score=round(score, 4),
                passed=score >= self._threshold,
                explanation=f"RAGAS context utilization: {score:.4f}",
            )
        except Exception as exc:
            logger.warning("ragas_context_utilization_failed", error=str(exc))
            return _error_result(sample, self.name, f"RAGAS context utilization failed: {exc}")


class ContextRecallEvaluator(_BaseRagasEvaluator):
    """Context Recall (via Ragas) — were all relevant facts retrieved?"""

    name = "context_recall"

    def __init__(
        self,
        llm_client: Any | None = None,
        threshold: float = 0.5,
        setup_error: str | None = None,
    ) -> None:
        super().__init__(
            llm_client=llm_client,
            threshold=threshold,
            setup_error=setup_error,
        )

    async def evaluate(self, sample: EvaluationSample) -> EvaluationResult:
        if not sample.ground_truth_answer:
            return _error_result(
                sample,
                self.name,
                "Ground truth answer is required for RAGAS context recall.",
            )

        error = self._guard_common()
        if error is not None:
            return _error_result(sample, self.name, error)

        try:
            from ragas.metrics._context_recall import ContextRecall

            aevaluate, Dataset = self._load_ragas_modules()
            dataset = Dataset.from_dict({
                "question": [sample.query],
                "contexts": [[c.get("content", "") for c in sample.retrieved_chunks[:10]]],
                "answer": [sample.response or ""],
                "ground_truth": [sample.ground_truth_answer],
            })
            metric = ContextRecall(llm=self._llm)
            result = await aevaluate(
                dataset,
                metrics=[metric],
                llm=self._llm,
                show_progress=False,
                raise_exceptions=True,
            )
            score = _normalise_score(result.scores[0].get("context_recall"))
            if score is None:
                return _error_result(
                    sample,
                    self.name,
                    "RAGAS returned a null/invalid context recall score.",
                )
            return EvaluationResult(
                sample_id=sample.sample_id,
                evaluator_name=self.name,
                score=round(score, 4),
                passed=score >= self._threshold,
                explanation=f"RAGAS context recall: {score:.4f}",
            )
        except Exception as exc:
            logger.warning("ragas_context_recall_failed", error=str(exc))
            return _error_result(sample, self.name, f"RAGAS context recall failed: {exc}")


class GroundednessEvaluator(_BaseRagasEvaluator):
    """Groundedness check — are answer claims supported by context?"""

    name = "groundedness"

    def __init__(
        self,
        llm_client: Any | None = None,
        threshold: float = 0.7,
        setup_error: str | None = None,
    ) -> None:
        super().__init__(
            llm_client=llm_client,
            threshold=threshold,
            setup_error=setup_error,
        )

    async def evaluate(self, sample: EvaluationSample) -> EvaluationResult:
        if not sample.response or not sample.context_used:
            return _error_result(sample, self.name, "Response or context missing.")

        error = self._guard_common()
        if error is not None:
            return _error_result(sample, self.name, error)

        try:
            from ragas.metrics._faithfulness import Faithfulness

            aevaluate, Dataset = self._load_ragas_modules()
            dataset = Dataset.from_dict({
                "question": [sample.query],
                "contexts": [[c.get("content", "") for c in sample.retrieved_chunks[:10]]],
                "answer": [sample.response],
            })
            metric = Faithfulness(llm=self._llm)
            result = await aevaluate(
                dataset,
                metrics=[metric],
                llm=self._llm,
                show_progress=False,
                raise_exceptions=True,
            )
            score = _normalise_score(result.scores[0].get("faithfulness"))
            if score is None:
                return _error_result(
                    sample,
                    self.name,
                    "RAGAS returned a null/invalid groundedness score.",
                )
            return EvaluationResult(
                sample_id=sample.sample_id,
                evaluator_name=self.name,
                score=round(score, 4),
                passed=score >= self._threshold,
                explanation=f"RAGAS groundedness: {score:.4f}",
            )
        except Exception as exc:
            logger.warning("ragas_groundedness_failed", error=str(exc))
            return _error_result(sample, self.name, f"RAGAS groundedness failed: {exc}")


class AnswerRelevanceEvaluator(_BaseRagasEvaluator):
    """Ragas answer relevancy metric."""

    name = "answer_relevance"

    def __init__(
        self,
        llm_client: Any | None = None,
        embeddings_client: Any | None = None,
        threshold: float = 0.6,
        setup_error: str | None = None,
    ) -> None:
        super().__init__(
            llm_client=llm_client,
            embeddings_client=embeddings_client,
            threshold=threshold,
            setup_error=setup_error,
        )

    async def evaluate(self, sample: EvaluationSample) -> EvaluationResult:
        if not sample.response:
            return _error_result(sample, self.name, "No response to evaluate.")

        error = self._guard_common()
        if error is not None:
            return _error_result(sample, self.name, error)
        if self._embeddings is None:
            return _error_result(
                sample,
                self.name,
                "RAGAS answer relevance requires an embeddings model.",
            )

        try:
            from ragas.metrics._answer_relevance import AnswerRelevancy

            aevaluate, Dataset = self._load_ragas_modules()
            dataset = Dataset.from_dict({
                "question": [sample.query],
                "answer": [sample.response],
            })
            metric = AnswerRelevancy(llm=self._llm, embeddings=self._embeddings)
            result = await aevaluate(
                dataset,
                metrics=[metric],
                llm=self._llm,
                embeddings=self._embeddings,
                show_progress=False,
                raise_exceptions=True,
            )
            score = _normalise_score(result.scores[0].get("answer_relevancy"))
            if score is None:
                return _error_result(
                    sample,
                    self.name,
                    "RAGAS returned a null/invalid answer relevance score.",
                )
            return EvaluationResult(
                sample_id=sample.sample_id,
                evaluator_name=self.name,
                score=round(score, 4),
                passed=score >= self._threshold,
                explanation=f"RAGAS answer relevance: {score:.4f}",
            )
        except Exception as exc:
            logger.warning("ragas_answer_relevance_failed", error=str(exc))
            return _error_result(sample, self.name, f"RAGAS answer relevance failed: {exc}")
