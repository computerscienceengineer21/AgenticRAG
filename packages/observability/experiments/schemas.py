"""
Experiment tracking schemas.

Tracks model versions, retriever configs, prompt versions, etc.
for A/B evaluation and regression detection.
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Dict, List, Optional
from uuid import UUID, uuid4

from pydantic import BaseModel, ConfigDict, Field


class ComponentVersions(BaseModel):
    """Versions of all swappable components in a RAG pipeline."""

    model_config = ConfigDict(extra="allow")

    llm_model: Optional[str] = None
    llm_provider: Optional[str] = None
    embedding_model: Optional[str] = None
    retriever_type: Optional[str] = None
    reranker_type: Optional[str] = None
    chunking_strategy: Optional[str] = None
    prompt_version: Optional[str] = None
    query_transform_config: Optional[str] = None


class ExperimentRun(BaseModel):
    """A single run of an experiment."""

    model_config = ConfigDict(extra="allow")

    run_id: UUID = Field(default_factory=uuid4)
    experiment_id: UUID
    name: str
    component_versions: ComponentVersions = Field(default_factory=ComponentVersions)

    # Evaluation results
    metrics: Dict[str, float] = Field(default_factory=dict)
    pass_rates: Dict[str, float] = Field(default_factory=dict)

    # Metadata
    dataset_name: Optional[str] = None
    num_samples: int = 0
    tags: Dict[str, str] = Field(default_factory=dict)
    notes: str = ""

    started_at: datetime = Field(
        default_factory=lambda: datetime.now(tz=timezone.utc)
    )
    completed_at: Optional[datetime] = None
    status: str = "running"  # running | completed | failed


class Experiment(BaseModel):
    """An experiment grouping multiple runs for comparison."""

    model_config = ConfigDict(extra="forbid")

    experiment_id: UUID = Field(default_factory=uuid4)
    name: str
    description: str = ""
    hypothesis: str = ""
    runs: List[ExperimentRun] = Field(default_factory=list)
    created_at: datetime = Field(
        default_factory=lambda: datetime.now(tz=timezone.utc)
    )
    tags: Dict[str, str] = Field(default_factory=dict)

    def add_run(self, run: ExperimentRun) -> None:
        """Add a run to the experiment."""
        self.runs.append(run)

    def get_best_run(self, metric: str) -> Optional[ExperimentRun]:
        """Return the run with the highest value for a given metric."""
        completed = [r for r in self.runs if r.status == "completed"]
        if not completed:
            return None
        return max(completed, key=lambda r: r.metrics.get(metric, 0.0))


class ExperimentComparison(BaseModel):
    """Comparison between two experiment runs."""

    model_config = ConfigDict(extra="forbid")

    baseline_run_id: UUID
    candidate_run_id: UUID
    metric_deltas: Dict[str, float] = Field(default_factory=dict)
    regressions: List[str] = Field(default_factory=list)
    improvements: List[str] = Field(default_factory=list)
    is_regression: bool = False
    summary: str = ""
