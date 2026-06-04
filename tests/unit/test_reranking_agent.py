"""Unit tests for reranking pipeline component."""

from __future__ import annotations

from dataclasses import dataclass

import pytest

from packages.core.context import ExecutionContext
from packages.core.registry import StrategyRegistry, ToolRegistry
from packages.retrieval.reranking_agent import ReRankingAgent
from packages.shared.types import RetrievalResult, Chunk


@dataclass
class _FakeRerankStrategy:
    config: dict

    async def execute(self, retrieval_result, context):
        return RetrievalResult(
            chunks=list(reversed(retrieval_result.chunks)),
            scores=list(reversed(retrieval_result.scores)),
            metadata={"reranked": True},
        )


@pytest.mark.asyncio
async def test_rerank_reorders_chunks_and_returns_result():
    registry = StrategyRegistry()
    registry.register_strategy("reranking", "cross_encoder", _FakeRerankStrategy, override=True)
    agent = ReRankingAgent(strategy_registry=registry, tool_registry=ToolRegistry())
    original = RetrievalResult(
        chunks=[
            Chunk(id="c1", content="one", document_id="d1", chunk_index=0),
            Chunk(id="c2", content="two", document_id="d2", chunk_index=1),
        ],
        scores=[0.2, 0.9],
    )

    result = await agent.rerank(original, strategy="cross_encoder", context=ExecutionContext())

    assert [c.id for c in result.chunks] == ["c2", "c1"]
    assert result.metadata["reranked"] is True


@pytest.mark.asyncio
async def test_rerank_returns_error_for_unknown_strategy():
    agent = ReRankingAgent(strategy_registry=StrategyRegistry(), tool_registry=ToolRegistry())
    original = RetrievalResult(chunks=[], scores=[])

    with pytest.raises(RuntimeError, match="Reranking failed"):
        await agent.rerank(original, strategy="missing", context=ExecutionContext())
