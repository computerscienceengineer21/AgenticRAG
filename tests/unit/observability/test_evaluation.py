"""
Unit tests for evaluation module.
"""

from unittest.mock import MagicMock, patch
import pytest
from packages.observability.evaluation.evaluators import (
    RetrievalRelevanceEvaluator, HallucinationEvaluator, 
    FaithfulnessEvaluator, AnswerRelevanceEvaluator
)
from packages.observability.evaluation.schemas import EvaluationSample, EvaluationDataset
from packages.observability.evaluation.pipeline import EvaluationPipeline


@pytest.fixture
def mock_llm():
    llm = MagicMock()
    # Mock LLM response for evaluators
    async def mock_complete(*args, **kwargs):
        return llm.complete.return_value
    llm.complete = MagicMock(side_effect=mock_complete)
    return llm


from uuid import uuid4

@pytest.fixture
def sample():
    return EvaluationSample(
        sample_id=uuid4(),
        query="What is RAG?",
        response="RAG stands for Retrieval-Augmented Generation.",
        context_used="RAG combines retrieval with generation.",
        retrieved_chunks=[{"content": "RAG is a technique..."}]
    )


@pytest.mark.asyncio
async def test_retrieval_relevance_evaluator(mock_llm, sample):
    # Setup mock response
    mock_llm.complete.return_value = MagicMock(
        content='{"overall_relevance_score": 0.9, "explanation": "Good"}'
    )
    
    evaluator = RetrievalRelevanceEvaluator(llm_client=mock_llm)
    result = await evaluator.evaluate(sample)
    
    assert result.score == 0.9
    assert result.passed is True
    assert result.evaluator_name == "retrieval_relevance"


@pytest.mark.asyncio
async def test_hallucination_evaluator(mock_llm, sample):
    mock_llm.complete.return_value = MagicMock(
        content='{"groundedness_score": 0.1, "explanation": "Hallucinated"}'
    )
    
    evaluator = HallucinationEvaluator(llm_client=mock_llm, threshold=0.7)
    result = await evaluator.evaluate(sample)
    
    assert result.score == 0.1
    assert result.passed is False


@pytest.mark.asyncio
async def test_evaluation_pipeline(mock_llm, sample):
    mock_llm.complete.return_value = MagicMock(
        content='{"score": 0.8, "overall_relevance_score": 0.8, "groundedness_score": 0.8, "faithfulness_score": 0.8, "explanation": "OK"}'
    )
    
    evaluators = [
        RetrievalRelevanceEvaluator(llm_client=mock_llm),
        HallucinationEvaluator(llm_client=mock_llm)
    ]
    
    pipeline = EvaluationPipeline(evaluators=evaluators)
    dataset = EvaluationDataset(name="test-ds", samples=[sample])
    
    report = await pipeline.run(dataset)
    
    assert len(report.results) == 2
    assert report.dataset_name == "test-ds"
    assert "retrieval_relevance" in report.pass_rates
    assert "hallucination" in report.pass_rates


def test_assert_pass_rates():
    report = MagicMock()
    report.pass_rates = {"hallucination": 0.85, "faithfulness": 0.95}
    
    pipeline = EvaluationPipeline(evaluators=[])
    
    # Should not raise
    pipeline.assert_pass_rates({"hallucination": 0.8}, report)
    
    # Should raise
    with pytest.raises(AssertionError):
        pipeline.assert_pass_rates({"hallucination": 0.9}, report)
