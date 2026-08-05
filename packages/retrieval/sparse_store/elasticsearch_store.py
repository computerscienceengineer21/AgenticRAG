"""Elasticsearch-backed BM25 sparse retrieval."""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import structlog

from packages.shared.types import Chunk

logger = structlog.get_logger(__name__)

INDEX_BODY = {
    "settings": {
        "number_of_shards": 1,
        "number_of_replicas": 0,
        "analysis": {"analyzer": {"default": {"type": "english"}}},
    },
    "mappings": {
        "properties": {
            "chunk_id": {"type": "keyword"},
            "corpus_id": {"type": "keyword"},
            "document_id": {"type": "keyword"},
            "chunk_index": {"type": "integer"},
            "content": {"type": "text"},
            "metadata": {"type": "object", "enabled": True},
        }
    },
}


class ElasticsearchSparseStore:
    """
    Persists chunk text in Elasticsearch and runs BM25 search.

    Use ``Chunk.id`` as the Elasticsearch document ``_id`` (align with Qdrant payload ``chunk_id``).
    Attach to context as ``context.metadata["sparse_store"]``.
    """

    def __init__(
        self,
        *,
        url: str = "http://localhost:9200",
        index_name: str = "chunks",
        request_timeout: int = 30,
    ) -> None:
        self.url = url
        self.index_name = index_name
        self.request_timeout = request_timeout
        self._client: Any = None

    def _get_client(self) -> Any:
        if self._client is None:
            try:
                from elasticsearch import Elasticsearch
            except ImportError as exc:
                raise ImportError(
                    "elasticsearch is required for sparse retrieval. "
                    "Install with: pip install 'elasticsearch>=8.12.0'"
                ) from exc

            self._client = Elasticsearch(self.url, request_timeout=self.request_timeout)
        return self._client

    @property
    def count(self) -> int:
        client = self._get_client()
        if not client.indices.exists(index=self.index_name):
            return 0
        return int(client.count(index=self.index_name).get("count", 0))

    def ensure_index(self, *, delete_existing: bool = False) -> None:
        client = self._get_client()
        exists = client.indices.exists(index=self.index_name)
        if exists and delete_existing:
            client.indices.delete(index=self.index_name)
            exists = False
        if not exists:
            client.indices.create(index=self.index_name, body=INDEX_BODY)
            logger.info("elasticsearch_index_created", index=self.index_name)

    @staticmethod
    def _doc_id(chunk: Chunk) -> str:
        return chunk.id

    @staticmethod
    def _to_source(chunk: Chunk) -> Dict[str, Any]:
        return {
            "chunk_id": chunk.id,
            "corpus_id": (chunk.metadata or {}).get("corpus_id"),
            "document_id": chunk.document_id,
            "chunk_index": chunk.chunk_index,
            "content": chunk.content,
            "metadata": chunk.metadata or {},
        }

    @staticmethod
    def _hit_to_chunk(hit: Dict[str, Any]) -> Chunk:
        source = hit.get("_source") or {}
        return Chunk(
            id=str(source.get("chunk_id", hit.get("_id", ""))),
            content=str(source.get("content", "")),
            document_id=str(source.get("document_id", "")),
            chunk_index=int(source.get("chunk_index", 0)),
            metadata={
                **dict(source.get("metadata") or {}),
                **({"corpus_id": str(source.get("corpus_id"))} if source.get("corpus_id") is not None else {}),
            },
        )

    def index_chunks(
        self,
        chunks: List[Chunk],
        *,
        batch_size: int = 500,
        refresh: bool = True,
        ensure_index: bool = True,
    ) -> int:
        """Bulk index or update chunks (upsert by ``chunk.id``)."""
        if not chunks:
            return 0

        if ensure_index:
            self.ensure_index()

        from elasticsearch.helpers import bulk

        client = self._get_client()
        actions = []
        for chunk in chunks:
            if not chunk.content.strip():
                continue
            actions.append(
                {
                    "_op_type": "index",
                    "_index": self.index_name,
                    "_id": self._doc_id(chunk),
                    "_source": self._to_source(chunk),
                }
            )

        indexed = 0
        for start in range(0, len(actions), batch_size):
            batch = actions[start : start + batch_size]
            success, errors = bulk(
                client,
                batch,
                raise_on_error=False,
                refresh=refresh if start + batch_size >= len(actions) else False,
            )
            indexed += success
            if errors:
                logger.warning(
                    "elasticsearch_bulk_partial_errors",
                    error_count=len(errors),
                    sample=str(errors[:3]),
                )

        if refresh and actions:
            client.indices.refresh(index=self.index_name)

        logger.info("elasticsearch_chunks_indexed", count=indexed, index=self.index_name)
        return indexed

    def search(
        self,
        query_text: str,
        *,
        top_k: int = 5,
        metadata_filters: Optional[Dict[str, Any]] = None,
    ) -> List[Tuple[Chunk, float]]:
        """BM25 search over ``content``."""
        if not query_text.strip():
            return []

        client = self._get_client()
        if not client.indices.exists(index=self.index_name) or self.count == 0:
            return []

        must: List[Dict[str, Any]] = [
            {"match": {"content": {"query": query_text, "operator": "or"}}},
        ]
        if metadata_filters:
            for key, value in metadata_filters.items():
                if value is None:
                    continue
                field_key = (
                    key
                    if key in {"corpus_id", "document_id", "chunk_id", "chunk_index"}
                    else f"metadata.{key}"
                )
                if isinstance(value, (list, tuple, set)):
                    values = [str(item) for item in value if item is not None]
                    if not values:
                        continue
                    must.append({"terms": {field_key: values}})
                else:
                    must.append({"term": {field_key: str(value)}})

        body = {
            "size": top_k,
            "query": {"bool": {"must": must}},
        }
        response = client.search(index=self.index_name, body=body)
        hits = response.get("hits", {}).get("hits", [])

        ranked: List[Tuple[Chunk, float]] = []
        for hit in hits:
            score = float(hit.get("_score") or 0.0)
            ranked.append((self._hit_to_chunk(hit), score))
        return ranked

    def fetch_by_content_type(
        self,
        content_type: str,
        *,
        document_ids: Optional[List[str]] = None,
        corpus_id: Optional[str] = None,
        limit: int = 50,
    ) -> List[Chunk]:
        """Fetch chunks of one content type outright, without ranking them.

        Some chunks describe what the corpus *contains* rather than answering a
        question, and a table's schema description is the clearest case: it is a
        dozen short lines that lose every BM25 contest to the pages of prose
        discussing the same subject. Retrieving it by relevance therefore fails
        precisely when it matters — the committee table in a bank's annual report
        ranks 87th for a question only that table can answer.

        Enumerating them instead turns "which tables exist here?" from a similarity
        problem into a lookup.

        Args:
            content_type: The ``metadata.content_type`` to fetch.
            document_ids: Restrict to these documents; ``None`` means all.
            corpus_id: Restrict to a corpus.
            limit: Ceiling on chunks returned.

        Returns:
            Matching chunks, or an empty list when the index is missing or the
            query fails — this is an enrichment, never a reason to fail a query.
        """
        client = self._get_client()
        try:
            if not client.indices.exists(index=self.index_name):
                return []
        except Exception:
            return []

        # `.keyword`, not the bare field: metadata values are mapped as analysed
        # text, so a term query against them matches only when the analyser happens
        # to leave the value as a single token. "table_schema" survived that;
        # "table" did not, and the fetch silently returned nothing.
        must: List[Dict[str, Any]] = [
            {"term": {"metadata.content_type.keyword": str(content_type)}}
        ]
        if document_ids:
            must.append({"terms": {"document_id": [str(d) for d in document_ids]}})
        if corpus_id:
            must.append({"term": {"corpus_id": str(corpus_id)}})

        try:
            response = client.search(
                index=self.index_name,
                body={"size": int(limit), "query": {"bool": {"must": must}}},
            )
        except Exception as exc:
            logger.warning(
                "sparse_fetch_by_content_type_failed",
                content_type=content_type,
                error=str(exc)[:200],
            )
            return []

        return [
            self._hit_to_chunk(hit)
            for hit in response.get("hits", {}).get("hits", [])
        ]

    def delete_by_document_id(self, document_id: str) -> int:
        """Delete all indexed chunks for ``document_id``."""
        if not document_id.strip():
            return 0

        client = self._get_client()
        if not client.indices.exists(index=self.index_name):
            return 0

        response = client.delete_by_query(
            index=self.index_name,
            body={"query": {"term": {"document_id": document_id}}},
            refresh=True,
        )
        deleted = int(response.get("deleted", 0) or 0)
        logger.info(
            "elasticsearch_document_deleted",
            document_id=document_id,
            deleted=deleted,
            index=self.index_name,
        )
        return deleted

    @classmethod
    def from_settings(cls) -> "ElasticsearchSparseStore":
        from packages.shared.config import get_settings

        settings = get_settings()
        es = settings.elasticsearch
        return cls(url=es.url, index_name=es.index_name, request_timeout=es.request_timeout)
