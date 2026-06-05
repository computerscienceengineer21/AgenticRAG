"""Unit tests for ElasticsearchSparseStore (mocked client)."""

from unittest.mock import MagicMock, patch

import pytest

from packages.retrieval.sparse_store.elasticsearch_store import ElasticsearchSparseStore
from packages.shared.types import Chunk


@pytest.fixture
def chunks() -> list[Chunk]:
    return [
        Chunk(
            id="doc-1::0",
            content="BM25 hybrid retrieval with Elasticsearch",
            document_id="doc-1",
            chunk_index=0,
        ),
        Chunk(
            id="doc-2::0",
            content="Agentic RAG pipeline orchestration",
            document_id="doc-2",
            chunk_index=0,
        ),
    ]


def test_hit_to_chunk_maps_fields():
    hit = {
        "_id": "doc-1::0",
        "_score": 1.5,
        "_source": {
            "chunk_id": "doc-1::0",
            "document_id": "doc-1",
            "chunk_index": 0,
            "content": "hello world",
            "metadata": {"lang": "en"},
        },
    }
    chunk = ElasticsearchSparseStore._hit_to_chunk(hit)
    assert chunk.id == "doc-1::0"
    assert chunk.content == "hello world"
    assert chunk.metadata["lang"] == "en"


@patch("elasticsearch.Elasticsearch")
def test_search_returns_ranked_chunks(mock_es_cls: MagicMock, chunks: list[Chunk]) -> None:
    client = MagicMock()
    mock_es_cls.return_value = client
    client.indices.exists.return_value = True
    client.count.return_value = {"count": 2}
    client.search.return_value = {
        "hits": {
            "hits": [
                {
                    "_id": chunks[0].id,
                    "_score": 2.0,
                    "_source": ElasticsearchSparseStore._to_source(chunks[0]),
                },
            ]
        }
    }

    store = ElasticsearchSparseStore(url="http://localhost:9200", index_name="test_chunks")
    ranked = store.search("BM25 elasticsearch", top_k=3)

    assert len(ranked) == 1
    assert ranked[0][0].id == chunks[0].id
    assert ranked[0][1] == 2.0
    client.search.assert_called_once()


@pytest.mark.asyncio
async def test_sparse_retrieval_uses_elasticsearch_when_sparse_store_in_context(
    chunks: list[Chunk],
) -> None:
    from packages.core.context import ExecutionContext
    from packages.retrieval.strategies.sparse import SparseRetrieval
    from packages.shared.types import Query

    store = MagicMock(spec=ElasticsearchSparseStore)
    store.index_name = "chunks"
    store.count = 2
    store.search.return_value = [(chunks[0], 1.0)]

    context = ExecutionContext()
    context.metadata["sparse_store"] = store

    strategy = SparseRetrieval({"top_k": 1, "sparse_backend": "elasticsearch"})
    result = await strategy.execute(Query(id="q1", text="BM25"), context)

    assert len(result.chunks) == 1
    assert result.metadata.get("sparse_backend") == "elasticsearch"
    store.search.assert_called_once()
