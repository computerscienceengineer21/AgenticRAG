"""Unit tests for ElasticsearchSparseStore (mocked client)."""

from unittest.mock import MagicMock, patch

import pytest

from packages.retrieval.sparse_store.elasticsearch_store import ElasticsearchSparseStore
from packages.shared.types import Chunk


class _FakeElasticsearchSparseStore(ElasticsearchSparseStore):
    def __init__(self, ranked: list[tuple[Chunk, float]]) -> None:
        super().__init__(url="http://localhost:9200", index_name="chunks")
        self._ranked = ranked
        self.search_calls = []

    @property
    def count(self) -> int:
        return len(self._ranked)

    def search(self, query_text: str, *, top_k: int = 5, metadata_filters=None):
        self.search_calls.append((query_text, top_k, metadata_filters))
        return self._ranked[:top_k]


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

    store = _FakeElasticsearchSparseStore([(chunks[0], 1.0)])

    context = ExecutionContext()
    context.metadata["sparse_store"] = store

    strategy = SparseRetrieval({"top_k": 1, "sparse_backend": "elasticsearch"})
    result = await strategy.execute(Query(id="q1", text="BM25"), context)

    assert len(result.chunks) == 1
    assert result.metadata.get("sparse_backend") == "elasticsearch"
    assert store.search_calls == [("BM25", 1, None)]


@patch("elasticsearch.Elasticsearch")
def test_delete_by_document_id_uses_delete_by_query(mock_es_cls: MagicMock) -> None:
    client = MagicMock()
    mock_es_cls.return_value = client
    client.indices.exists.return_value = True
    client.delete_by_query.return_value = {"deleted": 4}

    store = ElasticsearchSparseStore(url="http://localhost:9200", index_name="test_chunks")
    deleted = store.delete_by_document_id("doc-1")

    assert deleted == 4
    client.delete_by_query.assert_called_once_with(
        index="test_chunks",
        body={"query": {"term": {"document_id": "doc-1"}}},
        refresh=True,
    )


@patch("elasticsearch.Elasticsearch")
def test_delete_by_document_id_returns_zero_when_index_missing(mock_es_cls: MagicMock) -> None:
    client = MagicMock()
    mock_es_cls.return_value = client
    client.indices.exists.return_value = False

    store = ElasticsearchSparseStore(url="http://localhost:9200", index_name="test_chunks")
    deleted = store.delete_by_document_id("doc-1")

    assert deleted == 0
    client.delete_by_query.assert_not_called()
