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


def _delete_table_artifacts(document_id: str) -> bool:
    """Remove the document's queryable table artifacts from disk.

    Returns True when a directory was removed.
    """
    import shutil

    from packages.table_query.artifacts import artifact_dir

    target = artifact_dir() / document_id
    # Refuse to touch anything outside the configured artifact root.
    root = artifact_dir().resolve()
    resolved = target.resolve()
    if not str(resolved).startswith(str(root)) or resolved == root:
        return False
    if not resolved.is_dir():
        return False
    shutil.rmtree(resolved)
    logger.info("table_artifacts_deleted", document_id=document_id, path=str(resolved))
    return True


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

    # Table artifacts live on disk outside both stores, so deleting the chunks
    # would otherwise leave a queryable Parquet file for a document that no longer
    # exists. Best-effort: a stale file must not fail the deletion.
    try:
        _delete_table_artifacts(normalized_id)
    except Exception as exc:
        logger.warning(
            "table_artifacts_delete_failed", document_id=normalized_id, error=str(exc)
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
