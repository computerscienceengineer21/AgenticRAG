"""Hybrid retrieval: alpha fusion or RRF over dense + sparse."""

from __future__ import annotations

from typing import Dict, List, Tuple

from packages.core.context import ExecutionContext
from packages.retrieval.strategies.base import (
    RetrievalStrategy,
    normalize_scores,
    reciprocal_rank_fusion,
)
from packages.retrieval.strategies.base import resolve_dense_strategy_class
from packages.retrieval.strategies.sparse import SparseRetrieval
from packages.shared.types import Chunk, Query, RetrievalResult


class HybridRetrieval(RetrievalStrategy):
    """Combine dense and sparse rankings."""

    def __init__(self, config: dict) -> None:
        super().__init__(config)
        self.name = "hybrid"
        self.fusion = str(config.get("fusion", "alpha")).lower()
        self.alpha = float(config.get("alpha", 0.7))
        self.rrf_k = int(config.get("rrf_k", 60))

    async def execute(self, input_data: Query, context: ExecutionContext) -> RetrievalResult:
        dense_cfg = {**self.config, "top_k": max(self.top_k * 3, 20)}
        sparse_cfg = {**self.config, "top_k": max(self.top_k * 3, 20)}

        dense_cls = resolve_dense_strategy_class(dense_cfg)
        dense_result = await dense_cls(dense_cfg).execute(input_data, context)
        sparse_result = await SparseRetrieval(sparse_cfg).execute(input_data, context)

        if self.fusion == "rrf":
            return self._fuse_rrf(dense_result, sparse_result)
        return self._fuse_alpha(dense_result, sparse_result)

    def _fuse_alpha(self, dense: RetrievalResult, sparse: RetrievalResult) -> RetrievalResult:
        dense_map = {c.id: s for c, s in zip(dense.chunks, dense.scores)}
        sparse_map = {c.id: s for c, s in zip(sparse.chunks, sparse.scores)}
        all_chunks: Dict[str, Chunk] = {c.id: c for c in dense.chunks}
        all_chunks.update({c.id: c for c in sparse.chunks})

        dense_norm = normalize_scores([dense_map.get(cid, 0.0) for cid in all_chunks])
        sparse_norm = normalize_scores([sparse_map.get(cid, 0.0) for cid in all_chunks])

        ranked: List[Tuple[Chunk, float]] = []
        for i, chunk_id in enumerate(all_chunks):
            fused = self.alpha * dense_norm[i] + (1.0 - self.alpha) * sparse_norm[i]
            ranked.append((all_chunks[chunk_id], fused))

        ranked.sort(key=lambda x: x[1], reverse=True)
        return self._build_result(
            ranked,
            strategy=self.name,
            extra_metadata={"fusion": "alpha", "alpha": self.alpha},
        )

    def _fuse_rrf(self, dense: RetrievalResult, sparse: RetrievalResult) -> RetrievalResult:
        rankings = [
            [c.id for c in dense.chunks],
            [c.id for c in sparse.chunks],
        ]
        fused_scores = reciprocal_rank_fusion(rankings, k=self.rrf_k)

        all_chunks: Dict[str, Chunk] = {c.id: c for c in dense.chunks}
        all_chunks.update({c.id: c for c in sparse.chunks})

        ranked = sorted(
            ((all_chunks[cid], score) for cid, score in fused_scores.items()),
            key=lambda x: x[1],
            reverse=True,
        )
        return self._build_result(
            ranked,
            strategy=self.name,
            extra_metadata={"fusion": "rrf", "rrf_k": self.rrf_k},
        )
