"""
ExperimentTracker — manages experiment runs and comparisons.

Supports:
  - Creating and managing experiments
  - Recording run metrics
  - Comparing runs (A/B evaluation)
  - Regression detection
  - Persisting experiments to JSON
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional
from uuid import UUID

import structlog

from packages.observability.evaluation.schemas import EvaluationReport
from packages.observability.experiments.schemas import (
    ComponentVersions,
    Experiment,
    ExperimentComparison,
    ExperimentRun,
)

logger = structlog.get_logger(__name__)


class ExperimentTracker:
    """
    Tracks experiments, runs, and comparisons.

    Usage::

        tracker = ExperimentTracker(storage_path="./data/experiments")

        # Create experiment
        exp = tracker.create_experiment(
            name="hybrid_vs_dense_retrieval",
            hypothesis="Hybrid retrieval improves recall by 10%",
        )

        # Record a run
        run = tracker.start_run(
            experiment_id=exp.experiment_id,
            name="hybrid_run_1",
            component_versions=ComponentVersions(retriever_type="hybrid"),
        )

        # After evaluation:
        tracker.complete_run(run.run_id, report)

        # Compare runs:
        comparison = tracker.compare_runs(baseline_id, candidate_id)
        if comparison.is_regression:
            raise RuntimeError("Regression detected!")
    """

    def __init__(self, storage_path: str = "./data/experiments") -> None:
        self._storage_path = Path(storage_path)
        self._experiments: Dict[UUID, Experiment] = {}
        self._runs: Dict[UUID, ExperimentRun] = {}
        self.logger = logger.bind(component="experiment_tracker")

    def create_experiment(
        self,
        name: str,
        description: str = "",
        hypothesis: str = "",
        tags: Optional[Dict[str, str]] = None,
    ) -> Experiment:
        """
        Create a new experiment.

        Args:
            name:        Experiment name.
            description: Human-readable description.
            hypothesis:  What you expect to find.
            tags:        Key-value tags for filtering.

        Returns:
            Created Experiment.
        """
        exp = Experiment(
            name=name,
            description=description,
            hypothesis=hypothesis,
            tags=tags or {},
        )
        self._experiments[exp.experiment_id] = exp
        self.logger.info("experiment_created", name=name, id=str(exp.experiment_id))
        return exp

    def start_run(
        self,
        experiment_id: UUID,
        name: str,
        component_versions: Optional[ComponentVersions] = None,
        dataset_name: Optional[str] = None,
        tags: Optional[Dict[str, str]] = None,
        notes: str = "",
    ) -> ExperimentRun:
        """
        Start a new experiment run.

        Args:
            experiment_id:      Parent experiment ID.
            name:               Run name.
            component_versions: Versions of all pipeline components.
            dataset_name:       Evaluation dataset used.
            tags:               Key-value tags.
            notes:              Free-text notes.

        Returns:
            Created ExperimentRun.
        """
        if experiment_id not in self._experiments:
            raise KeyError(f"Experiment {experiment_id} not found.")

        run = ExperimentRun(
            experiment_id=experiment_id,
            name=name,
            component_versions=component_versions or ComponentVersions(),
            dataset_name=dataset_name,
            tags=tags or {},
            notes=notes,
            status="running",
        )
        self._runs[run.run_id] = run
        self._experiments[experiment_id].add_run(run)

        self.logger.info(
            "run_started",
            run_name=name,
            run_id=str(run.run_id),
            experiment_id=str(experiment_id),
        )
        return run

    def complete_run(
        self,
        run_id: UUID,
        report: EvaluationReport,
    ) -> ExperimentRun:
        """
        Mark a run as completed and record its evaluation metrics.

        Args:
            run_id:  Run identifier.
            report:  EvaluationReport from the evaluation pipeline.

        Returns:
            Updated ExperimentRun.
        """
        run = self._get_run(run_id)
        run.metrics = dict(report.mean_scores)
        run.pass_rates = dict(report.pass_rates)
        run.num_samples = report.total_samples
        run.completed_at = datetime.now(tz=timezone.utc)
        run.status = "completed"

        self.logger.info(
            "run_completed",
            run_id=str(run_id),
            metrics=run.metrics,
            pass_rates=run.pass_rates,
        )
        return run

    def fail_run(self, run_id: UUID, error: str) -> ExperimentRun:
        """Mark a run as failed."""
        run = self._get_run(run_id)
        run.status = "failed"
        run.notes = f"Failed: {error}"
        run.completed_at = datetime.now(tz=timezone.utc)
        self.logger.error("run_failed", run_id=str(run_id), error=error)
        return run

    def compare_runs(
        self,
        baseline_run_id: UUID,
        candidate_run_id: UUID,
        regression_threshold: float = -0.05,
    ) -> ExperimentComparison:
        """
        Compare two runs and detect regressions.

        A regression is detected when a metric drops by more than
        ``regression_threshold`` (default: -5%).

        Args:
            baseline_run_id:      The reference run.
            candidate_run_id:     The run being evaluated.
            regression_threshold: Minimum acceptable delta (negative = drop).

        Returns:
            ExperimentComparison with deltas and regression flags.
        """
        baseline = self._get_run(baseline_run_id)
        candidate = self._get_run(candidate_run_id)

        deltas: Dict[str, float] = {}
        regressions: List[str] = []
        improvements: List[str] = []

        all_metrics = set(baseline.metrics) | set(candidate.metrics)
        for metric in all_metrics:
            base_val = baseline.metrics.get(metric, 0.0)
            cand_val = candidate.metrics.get(metric, 0.0)
            delta = cand_val - base_val
            deltas[metric] = round(delta, 4)

            if delta < regression_threshold:
                regressions.append(
                    f"{metric}: {base_val:.3f} → {cand_val:.3f} (Δ{delta:+.3f})"
                )
            elif delta > 0.01:
                improvements.append(
                    f"{metric}: {base_val:.3f} → {cand_val:.3f} (Δ{delta:+.3f})"
                )

        is_regression = len(regressions) > 0
        summary_parts = []
        if improvements:
            summary_parts.append(f"Improvements: {', '.join(improvements)}")
        if regressions:
            summary_parts.append(f"Regressions: {', '.join(regressions)}")

        comparison = ExperimentComparison(
            baseline_run_id=baseline_run_id,
            candidate_run_id=candidate_run_id,
            metric_deltas=deltas,
            regressions=regressions,
            improvements=improvements,
            is_regression=is_regression,
            summary=" | ".join(summary_parts) if summary_parts else "No significant changes.",
        )

        self.logger.info(
            "runs_compared",
            baseline=str(baseline_run_id),
            candidate=str(candidate_run_id),
            is_regression=is_regression,
            num_regressions=len(regressions),
            num_improvements=len(improvements),
        )

        return comparison

    def save(self, experiment_id: UUID) -> None:
        """Persist an experiment to JSON."""
        exp = self._experiments.get(experiment_id)
        if not exp:
            raise KeyError(f"Experiment {experiment_id} not found.")

        self._storage_path.mkdir(parents=True, exist_ok=True)
        file_path = self._storage_path / f"{exp.name}_{exp.experiment_id}.json"

        with open(file_path, "w", encoding="utf-8") as f:
            f.write(exp.model_dump_json(indent=2))

        self.logger.info("experiment_saved", path=str(file_path))

    def load(self, file_path: str) -> Experiment:
        """Load an experiment from JSON."""
        path = Path(file_path)
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
        exp = Experiment(**data)
        self._experiments[exp.experiment_id] = exp
        for run in exp.runs:
            self._runs[run.run_id] = run
        self.logger.info("experiment_loaded", name=exp.name)
        return exp

    def list_experiments(self) -> List[Experiment]:
        """Return all tracked experiments."""
        return list(self._experiments.values())

    def _get_run(self, run_id: UUID) -> ExperimentRun:
        run = self._runs.get(run_id)
        if not run:
            raise KeyError(f"Run {run_id} not found.")
        return run
