"""Base retrieval strategy."""

from __future__ import annotations

from abc import abstractmethod
from typing import Any, Dict, List, Tuple

import numpy as np

from packages.core.context import ExecutionContext
from packages.core.strategies.base import Strategy
from packages.retrieval.sparse_store.elasticsearch_store import ElasticsearchSparseStore
from packages.shared.types import Chunk, Query, RetrievalResult


class RetrievalStrategy(Strategy[Query, RetrievalResult]):
    """Abstract base for retrieval strategies."""

    def __init__(self, config: Dict[str, Any]) -> None:
        super().__init__(name="retrieval", config=config)
        self.top_k = int(config.get("top_k") or 5)
        self.use_mmr = bool(config.get("use_mmr", False))
        self.fetch_k = int(config.get("fetch_k") or self.top_k)
        lambda_mult = config.get("lambda_mult")
        self.lambda_mult = float(0.7 if lambda_mult is None else lambda_mult)

    @abstractmethod
    async def execute(self, input_data: Query, context: ExecutionContext) -> RetrievalResult:
        raise NotImplementedError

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

    def _build_result(
        self,
        ranked: List[Tuple[Chunk, float]],
        *,
        strategy: str,
        extra_metadata: Dict[str, Any] | None = None,
    ) -> RetrievalResult:
        top = ranked[: max(self.top_k, self.fetch_k)]
        metadata: Dict[str, Any] = {"strategy": strategy}
        if self.use_mmr:
            top = self._apply_mmr(top)
            metadata.update(
                {
                    "use_mmr": True,
                    "fetch_k": self.fetch_k,
                    "lambda_mult": self.lambda_mult,
                }
            )
        else:
            top = top[: self.top_k]
        if extra_metadata:
            metadata.update(extra_metadata)
        return RetrievalResult(
            chunks=[c for c, _ in top],
            scores=[s for _, s in top],
            metadata=metadata,
        )

    def _apply_mmr(self, ranked: List[Tuple[Chunk, float]]) -> List[Tuple[Chunk, float]]:
        if not ranked:
            return []

        candidates = ranked[: max(self.top_k, self.fetch_k)]
        if len(candidates) <= self.top_k:
            return candidates[: self.top_k]

        lambda_mult = min(max(self.lambda_mult, 0.0), 1.0)
        relevance_scores = [float(score) for _, score in candidates]
        normalized_relevance = normalize_scores(relevance_scores)
        similarity_matrix = self._chunk_similarity_matrix([chunk for chunk, _ in candidates])

        selected_indices: List[int] = []
        remaining_indices = list(range(len(candidates)))

        while remaining_indices and len(selected_indices) < self.top_k:
            best_index = remaining_indices[0]
            best_score = float("-inf")

            for idx in remaining_indices:
                diversity_penalty = 0.0
                if selected_indices:
                    diversity_penalty = max(
                        similarity_matrix[idx][selected_idx] for selected_idx in selected_indices
                    )

                mmr_score = (
                    lambda_mult * normalized_relevance[idx]
                    - (1.0 - lambda_mult) * diversity_penalty
                )
                if mmr_score > best_score:
                    best_score = mmr_score
                    best_index = idx

            selected_indices.append(best_index)
            remaining_indices.remove(best_index)

        return [candidates[idx] for idx in selected_indices]

    def _chunk_similarity_matrix(self, chunks: List[Chunk]) -> List[List[float]]:
        token_sets = [set(self._tokenize_chunk(chunk)) for chunk in chunks]
        matrix: List[List[float]] = []
        for left_tokens in token_sets:
            row: List[float] = []
            for right_tokens in token_sets:
                row.append(self._jaccard_similarity(left_tokens, right_tokens))
            matrix.append(row)
        return matrix

    def _tokenize_chunk(self, chunk: Chunk) -> List[str]:
        return str(chunk.content).lower().split()

    @staticmethod
    def _jaccard_similarity(left: set[str], right: set[str]) -> float:
        if not left and not right:
            return 1.0
        union = left | right
        if not union:
            return 0.0
        return float(len(left & right) / len(union))


def normalize_scores(scores: List[float]) -> List[float]:
    if not scores:
        return []
    arr = np.array(scores, dtype=float)
    min_v, max_v = float(arr.min()), float(arr.max())
    if max_v - min_v < 1e-12:
        return [1.0] * len(scores)
    return ((arr - min_v) / (max_v - min_v)).tolist()


def resolve_dense_strategy_class(config: Dict[str, Any]):
    """Pick the durable dense retrieval backend."""
    backend = str(config.get("dense_backend", config.get("backend", "qdrant"))).lower()
    if backend in {"chroma", "dense_bge_m3"}:
        from packages.retrieval.strategies.dense_bge_m3 import BgeM3DenseRetrieval

        return BgeM3DenseRetrieval
    from packages.retrieval.strategies.dense_qdrant import QdrantDenseRetrieval

    return QdrantDenseRetrieval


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
