"""Unit tests for RetrievalAgent against in-memory raw corpus."""

import json
from pathlib import Path

import pytest

from packages.core.context import ExecutionContext
from packages.retrieval.corpus_store import InMemoryCorpusStore
from packages.retrieval.retrieval_agent import RetrievalAgent
from packages.retrieval.routing import resolve_retrieval_parameters
from packages.shared.types import Query

SAMPLE_CORPUS = (
    Path(__file__).resolve().parents[2] / "packages" / "retrieval" / "sample_data" / "corpus.json"
)


@pytest.fixture
def corpus() -> InMemoryCorpusStore:
    return InMemoryCorpusStore.from_raw_path(SAMPLE_CORPUS)


@pytest.fixture
def context(corpus: InMemoryCorpusStore) -> ExecutionContext:
    ctx = ExecutionContext()
    ctx.metadata["corpus"] = corpus
    return ctx


@pytest.fixture
def agent() -> RetrievalAgent:
    return RetrievalAgent.create_with_defaults()


@pytest.mark.asyncio
async def test_dense_retrieval_returns_chunks(agent, context):
    query = Query(id="t1", text="BM25 hybrid alpha fusion", metadata={})
    result = await agent.retrieve(query, strategy="dense", top_k=2, context=context)

    assert len(result.chunks) == 2
    assert len(result.scores) == 2
    assert result.chunks[0].document_id == "hybrid-search"


@pytest.mark.asyncio
async def test_hybrid_alpha_fusion(agent, context):
    query = Query(id="t2", text="agentic pipeline retrieval", metadata={})
    result = await agent.retrieve(
        query,
        strategy="hybrid",
        fusion="alpha",
        alpha=0.7,
        top_k=3,
        context=context,
    )

    assert len(result.chunks) == 3
    assert result.metadata.get("fusion") == "alpha"
    assert result.metadata.get("alpha") == 0.7


@pytest.mark.asyncio
async def test_routing_fact_unstructured_uses_dense(agent):
    params = resolve_retrieval_parameters(
        query_type="fact",
        document_type="unstructured",
    )
    assert params["strategy"] == "dense"
    assert params["top_k"] == 5


@pytest.mark.asyncio
async def test_retrieve_with_metadata_routing(agent, context):
    query = Query(
        id="t3",
        text="What is hybrid search?",
        metadata={"query_type": "fact", "document_type": "structured"},
    )
    result = await agent.retrieve(query, context=context)

    assert len(result.chunks) >= 1
    routing = agent.build_parameters(query)
    assert routing["strategy"] == "sparse"


@pytest.mark.asyncio
async def test_missing_corpus_fails(agent):
    query = Query(id="t4", text="anything")
    with pytest.raises(ValueError, match="corpus"):
        await agent.retrieve(query, context=ExecutionContext())


def test_load_raw_json_corpus():
    corpus = InMemoryCorpusStore.from_raw_path(SAMPLE_CORPUS)
    assert len(corpus.chunks) >= 3
