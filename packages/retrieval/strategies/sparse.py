"""Sparse BM25 retrieval backed by Elasticsearch only."""

from __future__ import annotations

from packages.core.context import ExecutionContext
from packages.retrieval.strategies.base import RetrievalStrategy
from packages.shared.types import Query, RetrievalResult


class SparseRetrieval(RetrievalStrategy):
    """BM25 via Elasticsearch."""

    def __init__(self, config: dict) -> None:
        super().__init__(config)
        self.name = "sparse"

    async def execute(self, input_data: Query, context: ExecutionContext) -> RetrievalResult:
        store = self._sparse_store(context)
        filters = (input_data.metadata or {}).get("metadata_filters")
        ranked = store.search(
            input_data.text,
            top_k=self.top_k,
            metadata_filters=filters if isinstance(filters, dict) else None,
        )
        return self._build_result(
            ranked,
            strategy=self.name,
            extra_metadata={"sparse_backend": "elasticsearch", "index": store.index_name},
        )
