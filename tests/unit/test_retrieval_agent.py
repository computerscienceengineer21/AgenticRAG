"""Unit tests for RetrievalAgent against durable retrieval backends only."""

from __future__ import annotations

from typing import List, Tuple

import numpy as np
import pytest

from packages.core.context import ExecutionContext
from packages.ingestion.vector_store_agent import QdrantVectorStore
from packages.retrieval.retrieval_agent import RetrievalAgent
from packages.retrieval.routing import resolve_retrieval_parameters
from packages.retrieval.sparse_store.elasticsearch_store import ElasticsearchSparseStore
from packages.retrieval.strategies.dense_qdrant import QdrantDenseRetrieval, _MODEL_CACHE
from packages.shared.types import Chunk, Query


class _FakeQdrantVectorStore(QdrantVectorStore):
    def __init__(self, ranked: List[Tuple[Chunk, float]]) -> None:
        super().__init__(url="http://localhost:6333", collection_name="documents")
        self._ranked = ranked
        self.search_calls = []

    @property
    def count(self) -> int:
        return len(self._ranked)

    def search(self, query_vector, *, top_k: int = 5, metadata_filters=None):
        self.search_calls.append((query_vector, top_k, metadata_filters))
        ranked = self._ranked
        if metadata_filters:
            ranked = [
                item
                for item in ranked
                if all(
                    (
                        item[0].document_id == value
                        if key == "document_id"
                        else item[0].metadata.get("corpus_id") == value
                        if key == "corpus_id"
                        else True
                    )
                    for key, value in metadata_filters.items()
                )
            ]
        return ranked[:top_k]


class _FakeElasticsearchSparseStore(ElasticsearchSparseStore):
    def __init__(self, ranked: List[Tuple[Chunk, float]]) -> None:
        super().__init__(url="http://localhost:9200", index_name="chunks")
        self._ranked = ranked
        self.search_calls = []

    @property
    def count(self) -> int:
        return len(self._ranked)

    def search(self, query_text: str, *, top_k: int = 5, metadata_filters=None):
        self.search_calls.append((query_text, top_k, metadata_filters))
        ranked = self._ranked
        if metadata_filters:
            ranked = [
                item
                for item in ranked
                if all(
                    (
                        item[0].document_id == value
                        if key == "document_id"
                        else item[0].metadata.get("corpus_id") == value
                        if key == "corpus_id"
                        else True
                    )
                    for key, value in metadata_filters.items()
                )
            ]
        return ranked[:top_k]


@pytest.fixture
def chunks() -> list[Chunk]:
    return [
        Chunk(id="c1", content="hybrid BM25 alpha fusion", document_id="hybrid-search", chunk_index=0, metadata={"corpus_id": "corp-a"}),
        Chunk(id="c2", content="agentic RAG pipeline planner", document_id="agentic-rag", chunk_index=0, metadata={"corpus_id": "corp-a"}),
        Chunk(id="c3", content="UPI API setup and onboarding guide", document_id="upi-doc", chunk_index=0, metadata={"corpus_id": "corp-b"}),
    ]


@pytest.fixture
def context(chunks: list[Chunk]) -> ExecutionContext:
    ctx = ExecutionContext()
    ctx.metadata["vector_store"] = _FakeQdrantVectorStore(
        [(chunks[2], 0.99), (chunks[0], 0.81), (chunks[1], 0.72)]
    )
    ctx.metadata["sparse_store"] = _FakeElasticsearchSparseStore(
        [(chunks[2], 5.4), (chunks[0], 3.1), (chunks[1], 2.7)]
    )
    return ctx


@pytest.fixture
def agent() -> RetrievalAgent:
    return RetrievalAgent.create_with_defaults()


@pytest.fixture(autouse=True)
def stub_qdrant_query_encoder(monkeypatch, request):
    _MODEL_CACHE.clear()
    if request.node.name == "test_dense_qdrant_reuses_shared_embedding_model":
        return
    monkeypatch.setattr(
        QdrantDenseRetrieval,
        "_encode_query",
        lambda self, text: [0.1, 0.2, 0.3],
    )


@pytest.mark.asyncio
async def test_dense_retrieval_returns_qdrant_chunks(agent, context):
    query = Query(id="t1", text="UPI API setup", metadata={})
    result = await agent.retrieve(query, strategy="dense", top_k=2, context=context)

    assert len(result.chunks) == 2
    assert len(result.scores) == 2
    assert result.chunks[0].document_id == "upi-doc"
    assert result.metadata["query_text"] == "UPI API setup"
    assert result.metadata["query_id"] == "t1"
    assert result.metadata["corpus_source_kind"] == "durable_store_only"


@pytest.mark.asyncio
async def test_dense_retrieval_filters_by_corpus_and_document_id(agent, context):
    query = Query(
        id="filtered-1",
        text="UPI API setup",
        metadata={
            "corpus_id": "corp-b",
            "document_id": "upi-doc",
            "metadata_filters": {"corpus_id": "corp-b", "document_id": "upi-doc"},
        },
    )

    result = await agent.retrieve(query, strategy="dense", top_k=5, context=context)

    assert [chunk.id for chunk in result.chunks] == ["c3"]
    assert result.metadata["corpus_id"] == "corp-b"
    assert result.metadata["document_ids"] == ["upi-doc"]
    assert context.metadata["vector_store"].search_calls[-1][2] == {
        "corpus_id": "corp-b",
        "document_id": "upi-doc",
    }


@pytest.mark.asyncio
async def test_hybrid_alpha_fusion_uses_durable_backends(agent, context):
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
async def test_retrieve_with_metadata_routing_uses_sparse(agent, context):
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
async def test_sparse_retrieval_filters_by_corpus_and_document_id(agent, context):
    query = Query(
        id="t3b",
        text="What is hybrid search?",
        metadata={
            "query_type": "fact",
            "document_type": "structured",
            "corpus_id": "corp-b",
            "document_id": "upi-doc",
            "metadata_filters": {"corpus_id": "corp-b", "document_id": "upi-doc"},
        },
    )
    result = await agent.retrieve(query, context=context)

    assert [chunk.id for chunk in result.chunks] == ["c3"]
    assert context.metadata["sparse_store"].search_calls[-1][2] == {
        "corpus_id": "corp-b",
        "document_id": "upi-doc",
    }


@pytest.mark.asyncio
async def test_missing_vector_store_fails_for_dense(agent):
    query = Query(id="t4", text="anything")
    with pytest.raises(ValueError, match="QdrantVectorStore"):
        await agent.retrieve(query, strategy="dense", context=ExecutionContext())


@pytest.mark.asyncio
async def test_dense_retrieval_applies_mmr_diversification(agent):
    chunks = [
        Chunk(id="dup-1", content="apple banana orchard fruit", document_id="doc-1", chunk_index=0),
        Chunk(id="dup-2", content="apple banana orchard fresh fruit", document_id="doc-2", chunk_index=0),
        Chunk(
            id="diverse-1",
            content="apple banana telescope galaxy observatory",
            document_id="doc-3",
            chunk_index=0,
        ),
    ]
    diverse_context = ExecutionContext()
    diverse_context.metadata["vector_store"] = _FakeQdrantVectorStore(
        [(chunks[0], 0.97), (chunks[1], 0.96), (chunks[2], 0.93)]
    )
    diverse_context.metadata["sparse_store"] = _FakeElasticsearchSparseStore([])

    query = Query(id="mmr-1", text="apple banana orchard")
    result = await agent.retrieve(
        query,
        strategy="dense",
        top_k=2,
        use_mmr=True,
        fetch_k=3,
        lambda_mult=0.0,
        context=diverse_context,
    )

    assert [chunk.id for chunk in result.chunks] == ["dup-1", "dup-2"]
    assert result.metadata["use_mmr"] is True
    assert result.metadata["fetch_k"] == 3
    assert result.metadata["lambda_mult"] == 0.0


@pytest.mark.asyncio
async def test_retrieve_ignores_none_overrides(agent, context):
    query = Query(id="t5", text="hybrid search", metadata={})

    result = await agent.retrieve(
        query,
        strategy="dense",
        top_k=2,
        fetch_k=None,
        lambda_mult=None,
        context=context,
    )

    assert len(result.chunks) == 2
    assert result.metadata["query_id"] == "t5"


def test_dense_qdrant_reuses_shared_embedding_model(monkeypatch):
    _MODEL_CACHE.clear()

    class _FakeSentenceTransformer:
        init_calls = 0

        def __init__(self, model_name, trust_remote_code):
            self.model_name = model_name
            self.trust_remote_code = trust_remote_code
            _FakeSentenceTransformer.init_calls += 1

        def encode(self, texts, normalize_embeddings=True, convert_to_numpy=True):
            assert normalize_embeddings is True
            assert convert_to_numpy is True
            return np.array([[0.1, 0.2, 0.3] for _ in texts], dtype=np.float32)

    import sys
    import types

    monkeypatch.setitem(
        sys.modules,
        "sentence_transformers",
        types.SimpleNamespace(SentenceTransformer=_FakeSentenceTransformer),
    )

    first = QdrantDenseRetrieval(config={})
    second = QdrantDenseRetrieval(config={})

    assert first._encode_query("first") == pytest.approx([0.1, 0.2, 0.3])
    assert second._encode_query("second") == pytest.approx([0.1, 0.2, 0.3])
    assert _FakeSentenceTransformer.init_calls == 1
