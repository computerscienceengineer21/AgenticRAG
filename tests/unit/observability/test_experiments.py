"""
Unit tests for experiment tracking module.
"""

from unittest.mock import MagicMock
import pytest
from uuid import uuid4
from packages.observability.experiments.tracker import ExperimentTracker
from packages.observability.experiments.schemas import ComponentVersions
from packages.observability.evaluation.schemas import EvaluationReport


@pytest.fixture
def tracker(tmp_path):
    return ExperimentTracker(storage_path=str(tmp_path))


def test_create_experiment(tracker):
    exp = tracker.create_experiment(
        name="test_exp",
        description="test desc",
        hypothesis="more is better"
    )
    
    assert exp.name == "test_exp"
    assert len(tracker.list_experiments()) == 1


def test_start_run(tracker):
    exp = tracker.create_experiment(name="exp")
    run = tracker.start_run(
        experiment_id=exp.experiment_id,
        name="run1",
        component_versions=ComponentVersions(retriever_type="dense")
    )
    
    assert run.name == "run1"
    assert run.status == "running"
    assert run.experiment_id == exp.experiment_id


def test_complete_run(tracker):
    exp = tracker.create_experiment(name="exp")
    run = tracker.start_run(experiment_id=exp.experiment_id, name="run1")
    
    report = MagicMock(spec=EvaluationReport)
    report.mean_scores = {"hallucination": 0.9}
    report.pass_rates = {"hallucination": 0.8}
    report.total_samples = 10
    
    updated_run = tracker.complete_run(run.run_id, report)
    
    assert updated_run.status == "completed"
    assert updated_run.metrics["hallucination"] == 0.9
    assert updated_run.pass_rates["hallucination"] == 0.8


def test_compare_runs(tracker):
    exp = tracker.create_experiment(name="exp")
    
    # Baseline
    r1 = tracker.start_run(experiment_id=exp.experiment_id, name="base")
    rep1 = MagicMock(spec=EvaluationReport)
    rep1.mean_scores = {"score": 0.8}
    rep1.pass_rates = {"score": 0.7}
    rep1.total_samples = 10
    tracker.complete_run(r1.run_id, rep1)
    
    # Candidate (improvement)
    r2 = tracker.start_run(experiment_id=exp.experiment_id, name="cand")
    rep2 = MagicMock(spec=EvaluationReport)
    rep2.mean_scores = {"score": 0.9}
    rep2.pass_rates = {"score": 0.85}
    rep2.total_samples = 10
    tracker.complete_run(r2.run_id, rep2)
    
    comparison = tracker.compare_runs(r1.run_id, r2.run_id)
    
    assert comparison.metric_deltas["score"] == 0.1
    assert not comparison.is_regression
    assert len(comparison.improvements) > 0


def test_compare_runs_regression(tracker):
    exp = tracker.create_experiment(name="exp")
    
    # Baseline
    r1 = tracker.start_run(experiment_id=exp.experiment_id, name="base")
    rep1 = MagicMock(spec=EvaluationReport)
    rep1.mean_scores = {"score": 0.8}
    rep1.pass_rates = {"score": 0.7}
    rep1.total_samples = 10
    tracker.complete_run(r1.run_id, rep1)
    
    # Candidate (regression)
    r2 = tracker.start_run(experiment_id=exp.experiment_id, name="cand")
    rep2 = MagicMock(spec=EvaluationReport)
    rep2.mean_scores = {"score": 0.6}
    rep2.pass_rates = {"score": 0.5}
    rep2.total_samples = 10
    tracker.complete_run(r2.run_id, rep2)
    
    comparison = tracker.compare_runs(r1.run_id, r2.run_id, regression_threshold=-0.1)
    
    assert comparison.is_regression
    assert len(comparison.regressions) > 0
