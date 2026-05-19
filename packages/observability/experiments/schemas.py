"""
Experiment tracking schemas.

Tracks model versions, retriever configs, prompt versions, etc.
for A/B evaluation and regression detection.
"""

from __future__ import annotations

from datetime import UTC, datetime
from uuid import UUID, uuid4

from pydantic import BaseModel, ConfigDict, Field


class ComponentVersions(BaseModel):
    """Versions of all swappable components in a RAG pipeline."""

    model_config = ConfigDict(extra="allow")

    llm_model: str | None = None
    llm_provider: str | None = None
    embedding_model: str | None = None
    retriever_type: str | None = None
    reranker_type: str | None = None
    chunking_strategy: str | None = None
    prompt_version: str | None = None
    query_transform_config: str | None = None


class ExperimentRun(BaseModel):
    """A single run of an experiment."""

    model_config = ConfigDict(extra="allow")

    run_id: UUID = Field(default_factory=uuid4)
    experiment_id: UUID
    name: str
    component_versions: ComponentVersions = Field(default_factory=ComponentVersions)

    # Evaluation results
    metrics: dict[str, float] = Field(default_factory=dict)
    pass_rates: dict[str, float] = Field(default_factory=dict)

    # Metadata
    dataset_name: str | None = None
    num_samples: int = 0
    tags: dict[str, str] = Field(default_factory=dict)
    notes: str = ""

    started_at: datetime = Field(
        default_factory=lambda: datetime.now(tz=UTC)
    )
    completed_at: datetime | None = None
    status: str = "running"  # running | completed | failed


class Experiment(BaseModel):
    """An experiment grouping multiple runs for comparison."""

    model_config = ConfigDict(extra="forbid")

    experiment_id: UUID = Field(default_factory=uuid4)
    name: str
    description: str = ""
    hypothesis: str = ""
    runs: list[ExperimentRun] = Field(default_factory=list)
    created_at: datetime = Field(
        default_factory=lambda: datetime.now(tz=UTC)
    )
    tags: dict[str, str] = Field(default_factory=dict)

    def add_run(self, run: ExperimentRun) -> None:
        """Add a run to the experiment."""
        self.runs.append(run)

    def get_best_run(self, metric: str) -> ExperimentRun | None:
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
    metric_deltas: dict[str, float] = Field(default_factory=dict)
    regressions: list[str] = Field(default_factory=list)
    improvements: list[str] = Field(default_factory=list)
    is_regression: bool = False
    summary: str = ""
