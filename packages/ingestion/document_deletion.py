"""Delete ingested document chunks from durable retrieval stores."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import structlog

from packages.ingestion.vector_store_agent import QdrantVectorStore
from packages.retrieval.sparse_store.elasticsearch_store import ElasticsearchSparseStore
from packages.shared.config import get_settings

logger = structlog.get_logger(__name__)


@dataclass(frozen=True)
class DocumentDeletionResult:
    document_id: str
    qdrant_deleted: int
    elasticsearch_deleted: int
    qdrant_error: Optional[str] = None
    elasticsearch_error: Optional[str] = None

    @property
    def status(self) -> str:
        return "deleted"


class DocumentDeletionError(Exception):
    """Raised when deletion fails against all configured backends."""


def delete_document(document_id: str) -> DocumentDeletionResult:
    """
    Remove all chunks for ``document_id`` from Qdrant and Elasticsearch.

    Succeeds if at least one backend delete completes. Raises
    ``DocumentDeletionError`` when both backends fail.
    """
    normalized_id = str(document_id or "").strip()
    if not normalized_id:
        raise ValueError("document_id is required")

    settings = get_settings()
    qdrant_deleted = 0
    elasticsearch_deleted = 0
    qdrant_error: Optional[str] = None
    elasticsearch_error: Optional[str] = None

    try:
        vector_store = QdrantVectorStore(
            url=settings.vector_store.qdrant_url,
            collection_name="documents",
        )
        qdrant_deleted = vector_store.delete_by_document_id(normalized_id)
    except Exception as exc:
        qdrant_error = str(exc)
        logger.warning("qdrant_document_delete_failed", document_id=normalized_id, error=qdrant_error)

    try:
        sparse_store = ElasticsearchSparseStore.from_settings()
        elasticsearch_deleted = sparse_store.delete_by_document_id(normalized_id)
    except Exception as exc:
        elasticsearch_error = str(exc)
        logger.warning(
            "elasticsearch_document_delete_failed",
            document_id=normalized_id,
            error=elasticsearch_error,
        )

    if qdrant_error and elasticsearch_error:
        raise DocumentDeletionError(
            f"Failed to delete document {normalized_id}: "
            f"qdrant={qdrant_error}; elasticsearch={elasticsearch_error}"
        )

    return DocumentDeletionResult(
        document_id=normalized_id,
        qdrant_deleted=qdrant_deleted,
        elasticsearch_deleted=elasticsearch_deleted,
        qdrant_error=qdrant_error,
        elasticsearch_error=elasticsearch_error,
    )
