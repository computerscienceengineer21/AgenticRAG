"""Unit tests for document deletion service and API route."""

from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient

from apps.api.main import create_app
from packages.ingestion.document_deletion import (
    DocumentDeletionError,
    DocumentDeletionResult,
    delete_document,
)


def test_delete_document_raises_when_both_backends_fail() -> None:
    with patch(
        "packages.ingestion.document_deletion.QdrantVectorStore.delete_by_document_id",
        side_effect=RuntimeError("qdrant down"),
    ), patch(
        "packages.ingestion.document_deletion.ElasticsearchSparseStore.delete_by_document_id",
        side_effect=RuntimeError("es down"),
    ):
        with pytest.raises(DocumentDeletionError, match="qdrant down"):
            delete_document("doc-1")


def test_delete_document_succeeds_when_one_backend_fails() -> None:
    with patch(
        "packages.ingestion.document_deletion.QdrantVectorStore.delete_by_document_id",
        side_effect=RuntimeError("qdrant down"),
    ), patch(
        "packages.ingestion.document_deletion.ElasticsearchSparseStore.delete_by_document_id",
        return_value=2,
    ):
        result = delete_document("doc-1")

    assert result.document_id == "doc-1"
    assert result.qdrant_deleted == 0
    assert result.elasticsearch_deleted == 2
    assert result.qdrant_error == "qdrant down"
    assert result.elasticsearch_error is None


def test_delete_document_returns_counts_from_both_backends() -> None:
    with patch(
        "packages.ingestion.document_deletion.QdrantVectorStore.delete_by_document_id",
        return_value=5,
    ), patch(
        "packages.ingestion.document_deletion.ElasticsearchSparseStore.delete_by_document_id",
        return_value=5,
    ):
        result = delete_document("doc-1")

    assert result == DocumentDeletionResult(
        document_id="doc-1",
        qdrant_deleted=5,
        elasticsearch_deleted=5,
    )


@pytest.fixture
def client() -> TestClient:
    return TestClient(create_app())


def test_delete_ingested_document_route_returns_deleted_counts(client: TestClient) -> None:
    with patch(
        "apps.api.routes.ingestion.delete_document",
        return_value=DocumentDeletionResult(
            document_id="doc-abc",
            qdrant_deleted=3,
            elasticsearch_deleted=3,
        ),
    ):
        response = client.delete("/api/v1/ingest/documents/doc-abc")

    assert response.status_code == 200
    payload = response.json()
    assert payload["document_id"] == "doc-abc"
    assert payload["qdrant_deleted"] == 3
    assert payload["elasticsearch_deleted"] == 3
    assert payload["status"] == "deleted"


def test_delete_ingested_document_route_returns_503_when_all_backends_fail(
    client: TestClient,
) -> None:
    with patch(
        "apps.api.routes.ingestion.delete_document",
        side_effect=DocumentDeletionError("both stores unavailable"),
    ):
        response = client.delete("/api/v1/ingest/documents/doc-abc")

    assert response.status_code == 503
    assert "both stores unavailable" in response.json()["detail"]


def test_delete_ingested_document_route_returns_404_for_blank_id(client: TestClient) -> None:
    response = client.delete("/api/v1/ingest/documents/%20")
    assert response.status_code == 404
