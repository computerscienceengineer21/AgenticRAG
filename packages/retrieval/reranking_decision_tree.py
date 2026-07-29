"""
Decision Tree Executor for the Reranking stage.

Maps LLM-inferred reranking decisions onto concrete ReRankingAgent strategy
parameters, implementing the reranking branch of the RAG pipeline flowchart:

    RR0       "Is reranking needed"   -> should_rerank            (LLM)
    RR_SIZE   "Candidate pool size"   -> derived from initial_k   (deterministic)
    CAS_CHECK "Need high precision"    -> need_high_precision      (LLM)
    MODEL1    "Choose reranker model"  -> rerank_model_preference  (LLM)

The candidate-pool branch is deterministic because the rerank step is planned
before retrieval runs; the planned ``initial_k`` is used as the pool proxy.
"""

from __future__ import annotations

from typing import Any, Dict

import structlog

logger = structlog.get_logger(__name__)


class RerankingDecisionTreeExecutor:
    """Translate LLM reranking decisions into reranking strategy config."""

    # RR_SIZE threshold: pools at or above this are "Large".
    LARGE_POOL_THRESHOLD = 50

    # SINGLE_FAST first-stage rerank_k window (cascading mode).
    CASCADING_MIN_CANDIDATE_K = 20
    CASCADING_MAX_CANDIDATE_K = 50

    # MODEL1 leaf nodes mapped to registered reranker models.
    PREFERENCE_MODEL_MAP = {
        "low_latency": "cross-encoder/ms-marco-MiniLM-L-6-v2",
        "balanced": "bge-reranker-base",
        "high_accuracy": "bge-reranker-large",
        "multilingual": "bge-reranker-v2-m3",
        "code": "code_aware",
    }
    DEFAULT_PREFERENCE = "balanced"

    def __init__(self) -> None:
        self.logger = logger.bind(component="rerank_decision_tree_executor")

    def build_reranking_config(
        self,
        decisions: Dict[str, Any],
        *,
        initial_k: int,
        query_type: str = "",
    ) -> Dict[str, Any]:
        """
        Build a reranking strategy block from LLM decisions and the planned pool.

        Args:
            decisions: LLM reranking decision map
                {
                    "should_rerank": bool,
                    "need_high_precision": bool,
                    "rerank_model_preference":
                        "low_latency" | "balanced" | "high_accuracy"
                        | "multilingual" | "code",
                }
            initial_k:  Planned retrieval size, used as the candidate-pool proxy.
            query_type: Canonical query type, used for the code-docs override.

        Returns:
            A reranking block: {enabled, candidate_k, mode, model}.
        """
        should_rerank = bool(decisions.get("should_rerank", False))

        # RR0 -> No: skip reranker, use retrieval score directly (RR_SKIP).
        if not should_rerank:
            return {
                "enabled": False,
                "candidate_k": None,
                "mode": "none",
                "model": "none",
            }

        need_high_precision = bool(decisions.get("need_high_precision", False))
        pool_size = max(int(initial_k or 0), 0)
        is_large_pool = pool_size >= self.LARGE_POOL_THRESHOLD

        # RR_SIZE + CAS_CHECK: cascade only for a large pool that needs precision.
        mode = "cascading" if (is_large_pool and need_high_precision) else "single"

        # MODEL1: pick by preference; code-docs queries always use the code model.
        preference = str(
            decisions.get("rerank_model_preference", self.DEFAULT_PREFERENCE)
        ).lower()
        if str(query_type).lower() == "code":
            preference = "code"
        model = self.PREFERENCE_MODEL_MAP.get(
            preference, self.PREFERENCE_MODEL_MAP[self.DEFAULT_PREFERENCE]
        )

        if mode == "cascading":
            candidate_k = min(
                max(pool_size, self.CASCADING_MIN_CANDIDATE_K),
                self.CASCADING_MAX_CANDIDATE_K,
            )
        else:
            candidate_k = pool_size or self.CASCADING_MIN_CANDIDATE_K

        self.logger.info(
            "reranking_config_built",
            should_rerank=should_rerank,
            need_high_precision=need_high_precision,
            mode=mode,
            model=model,
            candidate_k=candidate_k,
            pool_size=pool_size,
        )

        return {
            "enabled": True,
            "candidate_k": candidate_k,
            "mode": mode,
            "model": model,
        }

    def validate_decisions(self, decisions: Dict[str, Any]) -> bool:
        """
        Validate LLM reranking decisions against the flowchart's consistency rules.

        Returns True if decisions are usable, False to fall back to the policy.
        """
        should_rerank = bool(decisions.get("should_rerank", False))

        # RR0 -> No short-circuits the tree; nothing downstream applies.
        if not should_rerank:
            if decisions.get("need_high_precision"):
                self.logger.warning(
                    "decision_inconsistency",
                    rule="no_rerank_implies_no_high_precision",
                    decisions=decisions,
                )
                return False
            return True

        preference = str(
            decisions.get("rerank_model_preference", self.DEFAULT_PREFERENCE)
        ).lower()
        if preference not in self.PREFERENCE_MODEL_MAP:
            self.logger.warning(
                "decision_inconsistency",
                rule="unknown_model_preference",
                preference=preference,
            )
            return False

        return True
