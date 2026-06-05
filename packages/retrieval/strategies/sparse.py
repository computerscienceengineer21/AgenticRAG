"""Sparse BM25-style retrieval (Elasticsearch or in-memory fallback)."""

from __future__ import annotations

import math
from typing import List, Tuple

from packages.core.context import ExecutionContext
from packages.retrieval.corpus_store import InMemoryCorpusStore
from packages.retrieval.strategies.base import RetrievalStrategy
from packages.shared.types import Chunk, Query, RetrievalResult


class SparseRetrieval(RetrievalStrategy):
    """BM25 via Elasticsearch, or in-memory Okapi BM25 when corpus is provided."""

    def __init__(self, config: dict) -> None:
        super().__init__(config)
        self.name = "sparse"
        self.k1 = float(config.get("bm25_k1", 1.5))
        self.b = float(config.get("bm25_b", 0.75))

    async def execute(self, input_data: Query, context: ExecutionContext) -> RetrievalResult:
        if self._use_elasticsearch_sparse(context):
            return await self._execute_elasticsearch(input_data, context)
        return await self._execute_in_memory(input_data, context)

    async def _execute_elasticsearch(
        self, input_data: Query, context: ExecutionContext
    ) -> RetrievalResult:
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

    async def _execute_in_memory(
        self, input_data: Query, context: ExecutionContext
    ) -> RetrievalResult:
        corpus = self._corpus(context)
        query_terms = corpus.tokenize(input_data.text)
        ranked: List[Tuple[Chunk, float]] = []

        for chunk in corpus.chunks:
            score = self._bm25(query_terms, chunk, corpus)
            ranked.append((chunk, score))

        ranked.sort(key=lambda x: x[1], reverse=True)
        return self._build_result(
            ranked,
            strategy=self.name,
            extra_metadata={"sparse_backend": "in_memory"},
        )

    def _bm25(self, query_terms: List[str], chunk: Chunk, corpus: InMemoryCorpusStore) -> float:
        if not query_terms:
            return 0.0

        doc_terms = corpus.tokenize(chunk.content)
        if not doc_terms:
            return 0.0

        term_freq: dict[str, int] = {}
        for t in doc_terms:
            term_freq[t] = term_freq.get(t, 0) + 1

        doc_len = len(doc_terms)
        avg_dl = corpus.avg_doc_len or 1.0
        n_docs = corpus.num_docs or 1
        score = 0.0

        for term in set(query_terms):
            if term not in term_freq:
                continue
            tf = term_freq[term]
            df = corpus.document_frequency.get(term, 0)
            idf = math.log((n_docs - df + 0.5) / (df + 0.5) + 1.0)
            denom = tf + self.k1 * (1.0 - self.b + self.b * doc_len / avg_dl)
            score += idf * (tf * (self.k1 + 1.0)) / denom

        return score
