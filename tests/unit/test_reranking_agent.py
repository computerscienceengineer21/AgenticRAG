"""Unit tests for reranking pipeline component."""

from __future__ import annotations

import pytest

from packages.core.context import ExecutionContext
from packages.core.registry import StrategyRegistry, ToolRegistry
from packages.retrieval.reranking_agent import ReRankingAgent
from packages.retrieval.reranking_strategies import (
    CascadingReranking,
    CrossEncoderReranking,
    SingleStageReranking,
)
from packages.shared.types import RetrievalResult, Chunk


def _build_result() -> RetrievalResult:
    return RetrievalResult(
        chunks=[
            Chunk(id="c1", content="apple banana", document_id="d1", chunk_index=0),
            Chunk(id="c2", content="banana apple orchard", document_id="d2", chunk_index=1),
            Chunk(id="c3", content="galaxy telescope observatory", document_id="d3", chunk_index=2),
        ],
        scores=[0.2, 0.1, 0.9],
        metadata={"query_text": "banana orchard"},
    )


@pytest.mark.asyncio
async def test_cross_encoder_reranking_uses_model_scores(monkeypatch):
    strategy = CrossEncoderReranking(config={"candidate_k": 3})

    def fake_score(query_text, documents, model_name):
        assert query_text == "banana orchard"
        assert model_name == "cross-encoder/ms-marco-MiniLM-L-6-v2"
        return [0.1, 0.95, 0.2]

    monkeypatch.setattr(strategy, "_score_pairs_with_model", fake_score)

    result = await strategy.execute(_build_result(), ExecutionContext())

    assert [chunk.id for chunk in result.chunks] == ["c2", "c3", "c1"]
    assert result.metadata["reranker_backend"] == "model"
    assert result.metadata["reranker_model"] == "cross-encoder/ms-marco-MiniLM-L-6-v2"


@pytest.mark.asyncio
async def test_single_stage_reranking_falls_back_to_lexical_scores_when_model_fails(monkeypatch):
    strategy = SingleStageReranking(config={"model": "bge-reranker-base", "candidate_k": 3})

    def raise_error(query_text, documents, model_name):
        raise RuntimeError("model unavailable")

    monkeypatch.setattr(strategy, "_score_pairs_with_model", raise_error)

    result = await strategy.execute(_build_result(), ExecutionContext())

    assert [chunk.id for chunk in result.chunks][:2] == ["c2", "c1"]
    assert result.metadata["reranker_backend"] == "lexical-fallback"
    assert result.metadata["reranker_model"] == "bge-reranker-base"


@pytest.mark.asyncio
async def test_single_stage_reranking_uses_bedrock_rerank_api(monkeypatch):
    strategy = SingleStageReranking(
        config={
            "model": "bedrock:arn:aws:bedrock:us-east-1:123456789012:foundation-model/test-reranker",
            "candidate_k": 3,
        }
    )

    class _FakeBedrockClient:
        def rerank(self, **kwargs):
            assert kwargs["queries"][0]["textQuery"]["text"] == "banana orchard"
            assert kwargs["rerankingConfiguration"]["type"] == "BEDROCK_RERANKING_MODEL"
            assert kwargs["rerankingConfiguration"]["bedrockRerankingConfiguration"]["modelConfiguration"]["modelArn"] == (
                "arn:aws:bedrock:us-east-1:123456789012:foundation-model/test-reranker"
            )
            assert len(kwargs["sources"]) == 3
            return {
                "results": [
                    {"index": 1, "relevanceScore": 0.95},
                    {"index": 2, "relevanceScore": 0.3},
                    {"index": 0, "relevanceScore": 0.1},
                ]
            }

    monkeypatch.setattr(
        "packages.retrieval.reranking_strategies.get_or_load_bedrock_client",
        lambda region_name=None: _FakeBedrockClient(),
    )

    result = await strategy.execute(_build_result(), ExecutionContext())

    assert [chunk.id for chunk in result.chunks] == ["c2", "c3", "c1"]
    assert result.metadata["reranker_backend"] == "model"
    assert result.metadata["reranker_model"].startswith("bedrock:")


@pytest.mark.asyncio
async def test_cascading_reranking_respects_candidate_pool_and_second_stage(monkeypatch):
    strategy = CascadingReranking(config={"model": "bge-reranker-large", "candidate_k": 2})

    async def fake_rerank_candidates(self, query_text, ranked):
        if ranked[0][0].id == "c1":
            return ([ranked[1], ranked[0]], "stage-one")
        return (list(reversed(ranked)), "stage-two")

    monkeypatch.setattr(
        "packages.retrieval.reranking_strategies.SingleStageReranking._rerank_candidates",
        fake_rerank_candidates,
    )

    result = await strategy.execute(_build_result(), ExecutionContext())

    assert [chunk.id for chunk in result.chunks] == ["c1", "c2", "c3"]
    assert result.metadata["reranker_candidate_k"] == 2
    assert result.metadata["reranker_backend"] == "stage-one+stage-two"


@pytest.mark.asyncio
async def test_rerank_agent_returns_error_for_unknown_strategy():
    agent = ReRankingAgent(strategy_registry=StrategyRegistry(), tool_registry=ToolRegistry())
    original = RetrievalResult(chunks=[], scores=[])

    with pytest.raises(RuntimeError, match="Reranking failed"):
        await agent.rerank(original, strategy="missing", context=ExecutionContext())
