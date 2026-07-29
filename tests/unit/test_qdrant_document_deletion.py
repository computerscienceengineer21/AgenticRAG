"""Unit tests for QdrantVectorStore document deletion."""

from unittest.mock import MagicMock, patch

from packages.ingestion.vector_store_agent import QdrantVectorStore


class _FakeCollection:
    def __init__(self, name: str) -> None:
        self.name = name


@patch("packages.ingestion.vector_store_agent.QdrantVectorStore._get_client")
def test_delete_by_document_id_removes_matching_points(mock_get_client: MagicMock) -> None:
    client = MagicMock()
    mock_get_client.return_value = client
    client.get_collections.return_value.collections = [_FakeCollection("documents")]

    counts = iter([5, 2])
    client.count.return_value = MagicMock(count=next(counts))

    def refresh_count(**kwargs):
        client.count.return_value = MagicMock(count=next(counts))
        return None

    client.delete.side_effect = refresh_count

    store = QdrantVectorStore(url="http://localhost:6333", collection_name="documents")
    deleted = store.delete_by_document_id("doc-123")

    assert deleted == 3
    client.delete.assert_called_once()
    selector = client.delete.call_args.kwargs["points_selector"]
    assert selector.must[0].key == "document_id"


@patch("packages.ingestion.vector_store_agent.QdrantVectorStore._get_client")
def test_delete_by_document_id_returns_zero_when_collection_missing(
    mock_get_client: MagicMock,
) -> None:
    client = MagicMock()
    mock_get_client.return_value = client
    client.get_collections.return_value.collections = []

    store = QdrantVectorStore(url="http://localhost:6333", collection_name="documents")
    deleted = store.delete_by_document_id("doc-123")

    assert deleted == 0
    client.delete.assert_not_called()


def test_delete_by_document_id_returns_zero_for_blank_id() -> None:
    store = QdrantVectorStore(url="http://localhost:6333", collection_name="documents", use_in_memory=True)
    assert store.delete_by_document_id("") == 0
    assert store.delete_by_document_id("   ") == 0
