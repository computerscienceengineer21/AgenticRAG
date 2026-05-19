"""
Evaluation hooks for the QueryTransformAgent.

This module defines interfaces (Protocols + ABCs) for evaluating
transformation quality.  No evaluation logic is implemented here —
concrete evaluators live in packages/evaluation/ or external plugins.

Provided hooks:
  - QueryQualityEvaluator     — scores individual transformed queries
  - TransformationEvaluator   — scores the full QueryTransformOutput
  - RetrievalEffectivenessHook — measures downstream retrieval impact
  - AmbiguityReductionHook    — measures how much ambiguity was reduced
  - DecompositionQualityHook  — scores sub-question quality
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from packages.retrieval.query_transform.schemas import (
    QueryTransformInput,
    QueryTransformOutput,
)


# ---------------------------------------------------------------------------
# Evaluation result value objects
# ---------------------------------------------------------------------------


@dataclass
class QueryQualityScore:
    """Score for a single transformed query."""

    query: str
    score: float                          # 0.0 – 1.0
    dimensions: Dict[str, float] = field(default_factory=dict)
    notes: Optional[str] = None


@dataclass
class TransformationEvaluationResult:
    """Aggregate evaluation result for a full QueryTransformOutput."""

    overall_score: float                  # 0.0 – 1.0
    query_scores: List[QueryQualityScore] = field(default_factory=list)
    ambiguity_reduction: float = 0.0      # 0.0 – 1.0
    decomposition_quality: float = 0.0    # 0.0 – 1.0
    metadata_precision: float = 0.0       # 0.0 – 1.0
    strategy_appropriateness: float = 0.0 # 0.0 – 1.0
    metadata: Dict[str, Any] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Evaluator interfaces
# ---------------------------------------------------------------------------


class QueryQualityEvaluator(ABC):
    """
    Evaluates the quality of individual transformed queries.

    Implementations may use:
      - LLM-as-judge scoring
      - Embedding similarity to ground truth
      - Retrieval recall@k on a labelled dataset
    """

    @abstractmethod
    async def evaluate_query(
        self,
        original_query: str,
        transformed_query: str,
        context: Optional[Dict[str, Any]] = None,
    ) -> QueryQualityScore:
        """
        Score a single transformed query.

        Args:
            original_query:    The user's original query.
            transformed_query: The transformed variant to evaluate.
            context:           Optional evaluation context (ground truth, etc.).

        Returns:
            QueryQualityScore with score and dimension breakdown.
        """
        raise NotImplementedError

    async def evaluate_batch(
        self,
        original_query: str,
        transformed_queries: List[str],
        context: Optional[Dict[str, Any]] = None,
    ) -> List[QueryQualityScore]:
        """
        Score multiple transformed queries.

        Default implementation calls evaluate_query() sequentially.
        Override for batched evaluation.
        """
        results = []
        for q in transformed_queries:
            score = await self.evaluate_query(original_query, q, context)
            results.append(score)
        return results


class TransformationEvaluator(ABC):
    """
    Evaluates the full QueryTransformOutput holistically.

    Assesses:
      - Query quality across all variants
      - Ambiguity reduction
      - Decomposition quality
      - Metadata filter precision
      - Strategy appropriateness
    """

    @abstractmethod
    async def evaluate(
        self,
        input_data: QueryTransformInput,
        output: QueryTransformOutput,
        ground_truth: Optional[Dict[str, Any]] = None,
    ) -> TransformationEvaluationResult:
        """
        Evaluate a complete transformation.

        Args:
            input_data:   Original agent input.
            output:       Agent output to evaluate.
            ground_truth: Optional reference data for supervised evaluation.

        Returns:
            TransformationEvaluationResult with scores and breakdown.
        """
        raise NotImplementedError


class RetrievalEffectivenessHook(ABC):
    """
    Measures the downstream retrieval impact of query transformations.

    Implementations run the transformed queries against a retrieval system
    and measure recall, precision, or MRR against labelled relevance data.
    """

    @abstractmethod
    async def measure(
        self,
        output: QueryTransformOutput,
        relevant_doc_ids: List[str],
        retrieval_results: List[Dict[str, Any]],
    ) -> Dict[str, float]:
        """
        Measure retrieval effectiveness.

        Args:
            output:            QueryTransformOutput that drove retrieval.
            relevant_doc_ids:  Ground-truth relevant document IDs.
            retrieval_results: Actual retrieval results (list of {id, score}).

        Returns:
            Dict of metric_name -> value (e.g. {"recall@10": 0.8, "mrr": 0.6}).
        """
        raise NotImplementedError


class AmbiguityReductionHook(ABC):
    """Measures how much ambiguity was reduced by the transformation."""

    @abstractmethod
    async def measure(
        self,
        original_query: str,
        normalized_query: str,
        ambiguity_score_before: float,
        ambiguity_score_after: float,
    ) -> float:
        """
        Return a reduction score in [0, 1].

        Args:
            original_query:        Raw user query.
            normalized_query:      Agent-normalised query.
            ambiguity_score_before: Ambiguity score of original query.
            ambiguity_score_after:  Ambiguity score of normalised query.

        Returns:
            Reduction score: 1.0 = fully resolved, 0.0 = no improvement.
        """
        raise NotImplementedError


class DecompositionQualityHook(ABC):
    """Scores the quality of query decomposition."""

    @abstractmethod
    async def measure(
        self,
        original_query: str,
        decomposed_queries: List[str],
    ) -> float:
        """
        Score decomposition quality in [0, 1].

        Args:
            original_query:    The original complex query.
            decomposed_queries: Sub-questions produced by DecompositionTool.

        Returns:
            Quality score: 1.0 = perfect decomposition, 0.0 = poor.
        """
        raise NotImplementedError
