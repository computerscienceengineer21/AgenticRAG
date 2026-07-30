"""Runtime bounds for a single deep research run.

Separated from :mod:`packages.shared.config` so the agent depends on a plain
dataclass rather than on pydantic settings — this keeps it trivially
constructible in tests and lets a request override the defaults.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import structlog

from packages.deep_research.schemas import HARD_DEPTH_CAP

logger = structlog.get_logger(__name__)

# Ceilings applied to per-request overrides so a caller cannot ask for an
# unbounded run. Depth is additionally capped by HARD_DEPTH_CAP.
_MAX_TOTAL_HOPS_CEILING = 40
_MAX_BREADTH_CEILING = 6
_MAX_TIME_BUDGET_S = 600.0


@dataclass
class DeepResearchRuntimeConfig:
    """Bounds and budgets for one deep research run.

    Attributes:
        max_depth: Sequential reason→retrieve hops, clamped to ``HARD_DEPTH_CAP``.
        max_total_hops: Total sub-question retrievals across the whole run.
        breadth: Sub-questions issued per hop.
        time_budget_s: Wall-clock ceiling for the loop.
        sub_question_top_k: Retrieval width per sub-question.
        max_evidence_chunks: Ceiling on the accumulated evidence pool.
        max_context_chars: Character budget for the synthesis context block.
        max_reasoning_context_chars: Character budget for planning/reflection blocks.
        stagnation_hops: Consecutive no-new-evidence hops before stopping.
        rerank_strategy: Reranking strategy applied to each sub-question's pool.
    """

    max_depth: int = 3
    max_total_hops: int = 12
    breadth: int = 3
    time_budget_s: float = 90.0
    sub_question_top_k: int = 6
    max_evidence_chunks: int = 40
    max_context_chars: int = 12000
    max_reasoning_context_chars: int = 6000
    stagnation_hops: int = 2
    rerank_strategy: str = "cross_encoder"

    def __post_init__(self) -> None:
        """Clamp every bound into a range that guarantees termination."""
        self.max_depth = max(1, min(int(self.max_depth), HARD_DEPTH_CAP))
        self.max_total_hops = max(1, min(int(self.max_total_hops), _MAX_TOTAL_HOPS_CEILING))
        self.breadth = max(1, min(int(self.breadth), _MAX_BREADTH_CEILING))
        self.time_budget_s = max(1.0, min(float(self.time_budget_s), _MAX_TIME_BUDGET_S))
        self.sub_question_top_k = max(1, int(self.sub_question_top_k))
        self.max_evidence_chunks = max(1, int(self.max_evidence_chunks))
        self.max_context_chars = max(1000, int(self.max_context_chars))
        self.max_reasoning_context_chars = max(500, int(self.max_reasoning_context_chars))
        self.stagnation_hops = max(1, int(self.stagnation_hops))

    def merged_with(self, overrides: Mapping[str, Any] | None) -> DeepResearchRuntimeConfig:
        """Return a copy with per-request overrides applied and re-clamped.

        Unknown keys and unusable values are ignored rather than raising — a
        malformed ``parameters.deep_research`` block must not fail the query.

        Args:
            overrides: Partial mapping of field name to value.

        Returns:
            A new, clamped config. ``self`` is left unchanged.
        """
        if not overrides:
            return self

        fields: dict[str, Any] = {
            "max_depth": self.max_depth,
            "max_total_hops": self.max_total_hops,
            "breadth": self.breadth,
            "time_budget_s": self.time_budget_s,
            "sub_question_top_k": self.sub_question_top_k,
            "max_evidence_chunks": self.max_evidence_chunks,
            "max_context_chars": self.max_context_chars,
            "max_reasoning_context_chars": self.max_reasoning_context_chars,
            "stagnation_hops": self.stagnation_hops,
            "rerank_strategy": self.rerank_strategy,
        }
        for key, value in overrides.items():
            if key not in fields or value is None:
                continue
            try:
                fields[key] = type(fields[key])(value)
            except (TypeError, ValueError):
                logger.warning("deep_research_override_ignored", key=key, value=value)

        return DeepResearchRuntimeConfig(**fields)
