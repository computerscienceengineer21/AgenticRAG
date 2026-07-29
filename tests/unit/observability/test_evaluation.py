"""Unit tests for evaluation modules."""

import sys
import types
from unittest.mock import MagicMock
from uuid import uuid4

import pytest

from packages.observability.evaluation.evaluators import (
    AnswerRelevanceEvaluator,
    FaithfulnessEvaluator,
    HallucinationEvaluator,
    RetrievalRelevanceEvaluator,
)
from packages.observability.evaluation.pipeline import EvaluationPipeline
from packages.observability.evaluation.ragas_evaluators import (
    AnswerRelevanceEvaluator as RagasAnswerRelevanceEvaluator,
    ContextPrecisionEvaluator,
    ContextUtilizationEvaluator,
)
from packages.observability.evaluation.schemas import (
    EvaluationDataset,
    EvaluationReport,
    EvaluationSample,
)


@pytest.fixture
def mock_llm():
    llm = MagicMock()

    async def mock_complete(*args, **kwargs):
        return llm.complete.return_value

    llm.complete = MagicMock(side_effect=mock_complete)
    return llm


@pytest.fixture
def sample():
    return EvaluationSample(
        sample_id=uuid4(),
        query="What is RAG?",
        response="RAG stands for Retrieval-Augmented Generation.",
        context_used="RAG combines retrieval with generation.",
        retrieved_chunks=[{"content": "RAG is a technique..."}],
    )


@pytest.mark.asyncio
async def test_retrieval_relevance_evaluator_with_llm(mock_llm, sample):
    mock_llm.complete.return_value = MagicMock(
        content='{"overall_relevance_score": 0.9, "explanation": "Good"}'
    )

    evaluator = RetrievalRelevanceEvaluator(llm_client=mock_llm)
    result = await evaluator.evaluate(sample)

    assert result.score == 0.9
    assert result.passed is True
    assert result.evaluator_name == "retrieval_relevance"


@pytest.mark.asyncio
async def test_prompt_evaluators_fail_without_llm(sample):
    evaluators = [
        RetrievalRelevanceEvaluator(),
        HallucinationEvaluator(),
        FaithfulnessEvaluator(),
        AnswerRelevanceEvaluator(),
    ]

    results = [await evaluator.evaluate(sample) for evaluator in evaluators]

    assert all(result.score is None for result in results)
    assert all(result.passed is False for result in results)
    assert all("error" in result.metadata for result in results)


@pytest.mark.asyncio
async def test_ragas_evaluator_returns_null_score_on_setup_error(sample):
    evaluator = ContextPrecisionEvaluator(setup_error="RAGAS import failed")
    result = await evaluator.evaluate(sample)

    assert result.score is None
    assert result.passed is False
    assert result.metadata["error"] == "RAGAS import failed"


@pytest.mark.asyncio
async def test_context_utilization_binds_llm_to_ragas_metric(sample, monkeypatch):
    captured = {}

    class FakeDataset:
        @staticmethod
        def from_dict(data):
            return data

    async def fake_aevaluate(dataset, metrics, llm, show_progress, raise_exceptions):
        captured["dataset"] = dataset
        captured["metric"] = metrics[0]
        captured["llm"] = llm

        class Result:
            scores = [{"context_utilization": 0.75}]

        return Result()

    class FakeContextUtilization:
        def __init__(self, llm=None, **kwargs):
            captured["metric_llm"] = llm

    monkeypatch.setattr(
        ContextUtilizationEvaluator,
        "_load_ragas_modules",
        staticmethod(lambda: (fake_aevaluate, FakeDataset)),
    )
    monkeypatch.setitem(
        sys.modules,
        "ragas.metrics._context_precision",
        types.SimpleNamespace(ContextUtilization=FakeContextUtilization),
    )

    llm = object()
    evaluator = ContextUtilizationEvaluator(llm_client=llm)
    result = await evaluator.evaluate(sample)

    assert result.score == 0.75
    assert captured["llm"] is llm
    assert captured["metric_llm"] is llm


@pytest.mark.asyncio
async def test_answer_relevance_binds_llm_and_embeddings(sample, monkeypatch):
    captured = {}

    class FakeDataset:
        @staticmethod
        def from_dict(data):
            return data

    async def fake_aevaluate(
        dataset, metrics, llm, embeddings, show_progress, raise_exceptions
    ):
        captured["dataset"] = dataset
        captured["metric"] = metrics[0]
        captured["llm"] = llm
        captured["embeddings"] = embeddings

        class Result:
            scores = [{"answer_relevancy": 0.61}]

        return Result()

    class FakeAnswerRelevancy:
        def __init__(self, llm=None, embeddings=None, **kwargs):
            captured["metric_llm"] = llm
            captured["metric_embeddings"] = embeddings

    monkeypatch.setattr(
        RagasAnswerRelevanceEvaluator,
        "_load_ragas_modules",
        staticmethod(lambda: (fake_aevaluate, FakeDataset)),
    )
    monkeypatch.setitem(
        sys.modules,
        "ragas.metrics._answer_relevance",
        types.SimpleNamespace(AnswerRelevancy=FakeAnswerRelevancy),
    )

    llm = object()
    embeddings = object()
    evaluator = RagasAnswerRelevanceEvaluator(
        llm_client=llm,
        embeddings_client=embeddings,
    )
    result = await evaluator.evaluate(sample)

    assert result.score == 0.61
    assert captured["llm"] is llm
    assert captured["embeddings"] is embeddings
    assert captured["metric_llm"] is llm
    assert captured["metric_embeddings"] is embeddings


@pytest.mark.asyncio
async def test_evaluation_pipeline_aggregates_skip_null_scores(sample):
    class NullScoreEvaluator:
        name = "null_score"

        async def evaluate(self, sample):
            from packages.observability.evaluation.schemas import EvaluationResult

            return EvaluationResult(
                sample_id=sample.sample_id,
                evaluator_name=self.name,
                score=None,
                passed=False,
                explanation="setup failed",
                metadata={"error": "setup failed"},
            )

    pipeline = EvaluationPipeline(evaluators=[NullScoreEvaluator()])
    dataset = EvaluationDataset(name="test-ds", samples=[sample])

    report = await pipeline.run(dataset)

    assert report.mean_scores["null_score"] is None
    assert report.pass_rates["null_score"] == 0.0


def test_assert_pass_rates():
    report = EvaluationReport(
        dataset_name="test",
        evaluator_names=["groundedness"],
    )
    report.pass_rates = {"groundedness": 0.85}

    pipeline = EvaluationPipeline(evaluators=[])

    pipeline.assert_pass_rates({"groundedness": 0.8}, report)

    with pytest.raises(AssertionError):
        pipeline.assert_pass_rates({"groundedness": 0.9}, report)
