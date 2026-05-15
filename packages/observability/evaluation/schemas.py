"""
Pydantic schemas for the evaluation framework.

All evaluation data structures live here.
No evaluation logic in this file.
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Dict, List, Optional
from uuid import UUID, uuid4

from pydantic import BaseModel, ConfigDict, Field


class EvaluationSample(BaseModel):
    """
    A single evaluation sample — one row in an evaluation dataset.

    Captures the full RAG pipeline inputs and outputs needed to
    compute any evaluation metric.
    """

    model_config = ConfigDict(extra="allow")

    sample_id: UUID = Field(default_factory=uuid4)
    trace_id: Optional[str] = None
    request_id: Optional[str] = None

    # Input
    query: str
    rewritten_queries: List[str] = Field(default_factory=list)

    # Retrieval
    retrieved_chunks: List[Dict[str, Any]] = Field(default_factory=list)
    retrieval_scores: List[float] = Field(default_factory=list)
    reranked_chunks: List[Dict[str, Any]] = Field(default_factory=list)
    rerank_scores: List[float] = Field(default_factory=list)

    # Generation
    context_used: str = ""
    prompt_used: str = ""
    response: str = ""
    citations: List[str] = Field(default_factory=list)

    # Ground truth (for supervised evaluation)
    ground_truth_answer: Optional[str] = None
    ground_truth_chunks: List[str] = Field(default_factory=list)

    # User feedback
    user_rating: Optional[float] = None
    user_feedback: Optional[str] = None

    # Metadata
    created_at: datetime = Field(
        default_factory=lambda: datetime.now(tz=timezone.utc)
    )
    metadata: Dict[str, Any] = Field(default_factory=dict)


class EvaluationDataset(BaseModel):
    """A collection of evaluation samples."""

    model_config = ConfigDict(extra="forbid")

    dataset_id: UUID = Field(default_factory=uuid4)
    name: str
    description: str = ""
    samples: List[EvaluationSample] = Field(default_factory=list)
    created_at: datetime = Field(
        default_factory=lambda: datetime.now(tz=timezone.utc)
    )
    metadata: Dict[str, Any] = Field(default_factory=dict)

    def add_sample(self, sample: EvaluationSample) -> None:
        """Add a sample to the dataset."""
        self.samples.append(sample)

    def __len__(self) -> int:
        return len(self.samples)


class EvaluationResult(BaseModel):
    """Result of running a single evaluator on a single sample."""

    model_config = ConfigDict(extra="allow")

    sample_id: UUID
    evaluator_name: str
    score: float = Field(ge=0.0, le=1.0)
    passed: bool = True
    explanation: str = ""
    metadata: Dict[str, Any] = Field(default_factory=dict)
    evaluated_at: datetime = Field(
        default_factory=lambda: datetime.now(tz=timezone.utc)
    )


class EvaluationReport(BaseModel):
    """Aggregate report from running an evaluation pipeline."""

    model_config = ConfigDict(extra="forbid")

    report_id: UUID = Field(default_factory=uuid4)
    dataset_name: str
    evaluator_names: List[str]
    results: List[EvaluationResult] = Field(default_factory=list)

    # Aggregate metrics
    mean_scores: Dict[str, float] = Field(default_factory=dict)
    pass_rates: Dict[str, float] = Field(default_factory=dict)
    total_samples: int = 0
    failed_evaluations: int = 0

    created_at: datetime = Field(
        default_factory=lambda: datetime.now(tz=timezone.utc)
    )

    def compute_aggregates(self) -> None:
        """Compute mean scores and pass rates from results."""
        from collections import defaultdict

        scores_by_evaluator: Dict[str, List[float]] = defaultdict(list)
        passes_by_evaluator: Dict[str, List[bool]] = defaultdict(list)

        for result in self.results:
            scores_by_evaluator[result.evaluator_name].append(result.score)
            passes_by_evaluator[result.evaluator_name].append(result.passed)

        self.mean_scores = {
            name: round(sum(scores) / len(scores), 4)
            for name, scores in scores_by_evaluator.items()
        }
        self.pass_rates = {
            name: round(sum(passes) / len(passes), 4)
            for name, passes in passes_by_evaluator.items()
        }
        self.total_samples = len(
            {r.sample_id for r in self.results}
        )
