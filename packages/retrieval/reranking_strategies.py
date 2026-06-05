"""Minimal reranking strategies for orchestrated query execution."""

from __future__ import annotations

from packages.core.context import ExecutionContext
from packages.core.strategies.base import Strategy
from packages.shared.types import RetrievalResult


class _BaseRerankingStrategy(Strategy[RetrievalResult, RetrievalResult]):
    """Shared score-based reranker used until model-backed rerankers are wired in."""

    async def execute(
        self,
        input_data: RetrievalResult,
        context: ExecutionContext,
    ) -> RetrievalResult:
        ranked = sorted(
            zip(input_data.chunks, input_data.scores),
            key=lambda item: item[1],
            reverse=True,
        )

        return RetrievalResult(
            chunks=[chunk for chunk, _ in ranked],
            scores=[score for _, score in ranked],
            metadata={
                **dict(input_data.metadata or {}),
                "reranked": True,
                "reranker_strategy": self.name,
            },
        )


class SingleStageReranking(_BaseRerankingStrategy):
    """Single-stage reranker placeholder keyed by planner mode `single`."""

    def __init__(self, config: dict) -> None:
        super().__init__(name="single", config=config)


class CascadingReranking(_BaseRerankingStrategy):
    """Cascading reranker placeholder keyed by planner mode `cascading`."""

    def __init__(self, config: dict) -> None:
        super().__init__(name="cascading", config=config)


class CrossEncoderReranking(_BaseRerankingStrategy):
    """Cross-encoder alias used by direct reranker-agent callers/tests."""

    def __init__(self, config: dict) -> None:
        super().__init__(name="cross_encoder", config=config)

