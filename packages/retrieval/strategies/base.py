"""Base retrieval strategy."""

from __future__ import annotations

from abc import abstractmethod
from typing import Any, Dict, List, Tuple

import numpy as np

from packages.core.context import ExecutionContext
from packages.core.strategies.base import Strategy
from packages.retrieval.corpus_store import InMemoryCorpusStore
from packages.retrieval.sparse_store.elasticsearch_store import ElasticsearchSparseStore
from packages.shared.types import Chunk, Query, RetrievalResult


class RetrievalStrategy(Strategy[Query, RetrievalResult]):
    """Abstract base for retrieval strategies."""

    def __init__(self, config: Dict[str, Any]) -> None:
        super().__init__(name="retrieval", config=config)
        self.top_k = int(config.get("top_k", 5))

    @abstractmethod
    async def execute(self, input_data: Query, context: ExecutionContext) -> RetrievalResult:
        raise NotImplementedError

    def _corpus(self, context: ExecutionContext) -> InMemoryCorpusStore:
        corpus = context.get_metadata("corpus")
        if corpus is None:
            raise ValueError(
                "No corpus in context. Set context.metadata['corpus'] to an InMemoryCorpusStore."
            )
        if not isinstance(corpus, InMemoryCorpusStore):
            raise TypeError("context.metadata['corpus'] must be an InMemoryCorpusStore")
        if not corpus.chunks:
            raise ValueError("Corpus is empty; load raw documents before retrieval.")
        return corpus

    def _sparse_store(self, context: ExecutionContext) -> ElasticsearchSparseStore:
        store = context.get_metadata("sparse_store")
        if store is None:
            raise ValueError(
                "No sparse_store in context. Set context.metadata['sparse_store'] to an "
                "ElasticsearchSparseStore (index chunks after ingest)."
            )
        if not isinstance(store, ElasticsearchSparseStore):
            raise TypeError(
                "context.metadata['sparse_store'] must be an ElasticsearchSparseStore"
            )
        if store.count == 0:
            raise ValueError(
                "Elasticsearch index is empty; run SparseIndexAgent or index_chunks() first."
            )
        return store

    def _use_elasticsearch_sparse(self, context: ExecutionContext) -> bool:
        backend = str(self.config.get("sparse_backend", "")).lower()
        if backend in {"elasticsearch", "es"}:
            return True
        if backend in {"memory", "in_memory"}:
            return False
        return context.get_metadata("sparse_store") is not None

    def _build_result(
        self,
        ranked: List[Tuple[Chunk, float]],
        *,
        strategy: str,
        extra_metadata: Dict[str, Any] | None = None,
    ) -> RetrievalResult:
        top = ranked[: self.top_k]
        metadata: Dict[str, Any] = {"strategy": strategy}
        if extra_metadata:
            metadata.update(extra_metadata)
        return RetrievalResult(
            chunks=[c for c, _ in top],
            scores=[s for _, s in top],
            metadata=metadata,
        )


def normalize_scores(scores: List[float]) -> List[float]:
    if not scores:
        return []
    arr = np.array(scores, dtype=float)
    min_v, max_v = float(arr.min()), float(arr.max())
    if max_v - min_v < 1e-12:
        return [1.0] * len(scores)
    return ((arr - min_v) / (max_v - min_v)).tolist()


def resolve_dense_strategy_class(config: Dict[str, Any]):
    """Pick lexical dense vs BGE-M3 dense based on config."""
    backend = str(config.get("dense_backend", config.get("backend", "lexical"))).lower()
    if backend in {"bge_m3", "bge-m3", "dense_bge_m3"}:
        from packages.retrieval.strategies.dense_bge_m3 import BgeM3DenseRetrieval

        return BgeM3DenseRetrieval
    from packages.retrieval.strategies.dense import DenseRetrieval

    return DenseRetrieval


def reciprocal_rank_fusion(
    rankings: List[List[str]],
    *,
    k: int = 60,
) -> Dict[str, float]:
    fused: Dict[str, float] = {}
    for ranking in rankings:
        for rank, chunk_id in enumerate(ranking, start=1):
            fused[chunk_id] = fused.get(chunk_id, 0.0) + 1.0 / (k + rank)
    return fused
