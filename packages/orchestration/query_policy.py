from __future__ import annotations

from copy import deepcopy
import os
from pathlib import Path
from typing import Any

import yaml


QUERY_TYPE_ALIASES = {
    "fact": "factual",
    "factoid": "factual",
    "factual": "factual",
    "concept": "conceptual",
    "conceptual": "conceptual",
    "broad": "exploratory",
    "explore": "exploratory",
    "exploratory": "exploratory",
    "analytical": "analytical",
    "analysis": "analytical",
    "compare": "comparison",
    "comparative": "comparison",
    "comparison": "comparison",
    "multi-hop": "multi-hop",
    "multihop": "multi-hop",
    "deep-reasoning": "multi-hop",
    "summary": "summarization",
    "summarization": "summarization",
    "code-docs": "code",
    "code": "code",
    "technical": "code",
    "ambiguous": "ambiguous",
    "ambiguious": "ambiguous",
}


def canonicalize_query_type(query_type: str) -> str:
    normalized = (query_type or "").strip().lower().replace("_", "-")
    return QUERY_TYPE_ALIASES.get(normalized, "conceptual")


class QueryPolicyEngine:
    """Declarative query-policy evaluator loaded from YAML."""

    def __init__(self, policy_path: str | None = None) -> None:
        self.policy_path = self._resolve_policy_path(policy_path)
        self.policy = self._load_policy(self.policy_path)

    def _resolve_policy_path(self, explicit_path: str | None) -> Path:
        if explicit_path:
            return Path(explicit_path)

        env_path = os.getenv("QUERY_POLICY_PATH")
        if env_path:
            return Path(env_path)

        default_path = Path("configs/query_policy.yaml")
        if default_path.exists():
            return default_path

        project_root = Path(__file__).resolve().parents[2]
        return project_root / "configs" / "query_policy.yaml"

    def _load_policy(self, path: Path) -> dict[str, Any]:
        with open(path, "r", encoding="utf-8") as handle:
            loaded = yaml.safe_load(handle) or {}
        if not isinstance(loaded, dict):
            raise ValueError(f"Query policy at {path} must load to a mapping.")
        return loaded

    def should_skip_query_transform(self, signals: Any) -> tuple[bool, str]:
        """Return whether the planner should bypass QueryTransformAgent."""
        signal_state = self._normalize_signal_state(signals)
        policy_settings = self.policy.get("policy", {})

        if not policy_settings.get("skip_transform_when_clear", True):
            return False, ""

        if not signal_state["is_query_clear"]:
            return False, ""

        if signal_state["ambiguity_type"] != "none":
            return False, ""

        if signal_state["complexity"] != "simple":
            return False, ""

        skip_types = policy_settings.get(
            "skip_transform_query_types",
            ["factual", "conceptual"],
        )
        query_type = signal_state["query_type"]
        if query_type not in set(skip_types):
            return False, ""

        return (
            True,
            f"Skipped query transform for clear simple {query_type} query.",
        )

    def validate_query_transform_decision(self, signals: Any) -> bool:
        """Validate LLM should_query_transform against typed signal constraints."""
        signal_state = self._normalize_signal_state(signals)
        if "should_query_transform" not in signal_state:
            return False

        should_transform = bool(signal_state["should_query_transform"])
        if should_transform:
            return True

        if not signal_state["is_query_clear"]:
            return False
        if signal_state["ambiguity_type"] != "none":
            return False
        if signal_state["complexity"] != "simple":
            return False
        if signal_state["needs_decomposition"]:
            return False
        if signal_state["needs_comparison"]:
            return False
        if signal_state["needs_temporal_resolution"]:
            return False

        skip_types = self.policy.get("policy", {}).get(
            "skip_transform_query_types",
            ["factual", "conceptual"],
        )
        if signal_state["query_type"] not in set(skip_types):
            return False

        return True

    def select_strategy(self, signals: Any) -> dict[str, Any]:
        signal_state = self._normalize_signal_state(signals)
        query_type = signal_state["query_type"]
        ambiguity_type = "none" if signal_state["is_query_clear"] else signal_state["ambiguity_type"]

        profile = deepcopy(self.policy.get("query_type_profiles", {}).get(query_type, {}))
        if not profile:
            profile = deepcopy(self.policy.get("default_profile", {}))

        policy_settings = self.policy.get("policy", {})
        adjustments = self.policy.get("adjustments", [])

        retrieval_type = str(profile.get("retrieval_type", "hybrid"))
        initial_k = int(profile.get("initial_k", 15))
        type_transformation = str(profile.get("type_transformation", "semantic_rewrite"))
        generation_strategy = str(profile.get("generation_strategy", "standard"))
        final_k = int(profile.get("final_k", 8))

        for rule in adjustments:
            if self._matches(rule.get("when", {}), signal_state, ambiguity_type):
                apply = rule.get("apply", {})
                initial_k += int(apply.get("add_initial_k", 0) or 0)
                if "set_min_initial_k" in apply:
                    initial_k = max(initial_k, int(apply["set_min_initial_k"]))
                if "set_retrieval_type" in apply:
                    retrieval_type = str(apply["set_retrieval_type"])
                if "set_type_transformation" in apply:
                    type_transformation = str(apply["set_type_transformation"])
                if "set_generation_strategy" in apply:
                    generation_strategy = str(apply["set_generation_strategy"])
                if "set_final_k" in apply:
                    final_k = int(apply["set_final_k"])

        initial_k = min(
            max(initial_k, int(policy_settings.get("initial_k_min", 5))),
            int(policy_settings.get("initial_k_max", 60)),
        )

        split_k = ambiguity_type == "multiple_meanings" or signal_state["needs_comparison"]
        mmr_enabled = signal_state["need_diversity"] or query_type in set(
            policy_settings.get("mmr_query_types", [])
        )
        mmr_fetch_k = min(max(initial_k, 8), int(policy_settings.get("mmr_fetch_k_max", 60))) if mmr_enabled else None
        mmr_lambda = float(policy_settings.get("mmr_lambda", 0.65)) if mmr_enabled else None

        rerank_enabled = retrieval_type in set(policy_settings.get("rerank_retrieval_types", [])) or query_type in set(
            policy_settings.get("rerank_query_types", [])
        )
        candidate_k = min(max(initial_k, 5), int(policy_settings.get("rerank_candidate_k_max", 50))) if rerank_enabled else None
        rerank_mode = (
            "cascading"
            if rerank_enabled and candidate_k and candidate_k >= int(policy_settings.get("rerank_cascading_min_candidate_k", 35))
            else "single"
            if rerank_enabled
            else "none"
        )

        model_defaults = policy_settings.get("reranker_models", {})
        if not rerank_enabled:
            reranker_model = "none"
        elif query_type == "code":
            reranker_model = str(model_defaults.get("code", "code_aware"))
        elif (
            query_type in set(policy_settings.get("large_rerank_query_types", []))
            and initial_k >= int(policy_settings.get("large_rerank_min_initial_k", 28))
        ):
            reranker_model = str(model_defaults.get("large", "bge-reranker-large"))
        else:
            reranker_model = str(model_defaults.get("default", "bge-reranker-base"))

        final_k = min(
            max(final_k, int(policy_settings.get("final_k_min", 3))),
            min(initial_k, int(policy_settings.get("final_k_max", 15))),
        )

        clarity_transformation = str(
            policy_settings.get("clarity_transformations", {}).get(ambiguity_type, "none")
        )

        return {
            "query_type": query_type,
            "query_transform": {
                "is_query_clear": signal_state["is_query_clear"],
                "ambiguity_type": ambiguity_type,
                "clarity_transformation": clarity_transformation,
                "type_transformation": type_transformation,
            },
            "retrieval": {
                "retrieval_type": retrieval_type,
                "initial_k": initial_k,
                "query_variants": [],
                "split_k_across_variants": split_k,
            },
            "mmr": {
                "enabled": mmr_enabled,
                "fetch_k": mmr_fetch_k,
                "lambda_mult": mmr_lambda,
            },
            "reranking": {
                "enabled": rerank_enabled,
                "candidate_k": candidate_k,
                "mode": rerank_mode,
                "model": reranker_model,
            },
            "context": {
                "token_budget_constrained": initial_k >= int(policy_settings.get("token_budget_constrained_min_initial_k", 28)),
                "compression_enabled": query_type in set(policy_settings.get("compression_query_types", [])),
                "long_context_available": query_type in set(policy_settings.get("long_context_query_types", [])),
                "final_k": final_k,
            },
            "generation": {
                "strategy": generation_strategy,
            },
            "reason": signal_state["reason"] or "Declarative query policy selected strategy from typed query signals.",
        }

    def _normalize_signal_state(self, signals: Any) -> dict[str, Any]:
        if hasattr(signals, "to_dict"):
            state = signals.to_dict()
        elif isinstance(signals, dict):
            state = dict(signals)
        else:
            state = {
                "query_type": getattr(signals, "query_type"),
                "is_query_clear": getattr(signals, "is_query_clear"),
                "ambiguity_type": getattr(signals, "ambiguity_type"),
                "complexity": getattr(signals, "complexity"),
                "answer_shape": getattr(signals, "answer_shape"),
                "domain": getattr(signals, "domain"),
                "needs_decomposition": getattr(signals, "needs_decomposition"),
                "needs_comparison": getattr(signals, "needs_comparison"),
                "needs_temporal_resolution": getattr(signals, "needs_temporal_resolution"),
                "need_diversity": getattr(signals, "need_diversity"),
                "planner_confidence": getattr(signals, "planner_confidence"),
                "reason": getattr(signals, "reason", ""),
            }

        state["query_type"] = canonicalize_query_type(str(state.get("query_type", "conceptual")))
        state["is_query_clear"] = bool(state.get("is_query_clear", True))
        state["ambiguity_type"] = str(state.get("ambiguity_type", "none"))
        state["complexity"] = str(state.get("complexity", "simple"))
        state["answer_shape"] = str(state.get("answer_shape", "explanatory"))
        state["domain"] = str(state.get("domain", "general"))
        state["needs_decomposition"] = bool(state.get("needs_decomposition", False))
        state["needs_comparison"] = bool(state.get("needs_comparison", False))
        state["needs_temporal_resolution"] = bool(state.get("needs_temporal_resolution", False))
        state["need_diversity"] = bool(state.get("need_diversity", False))
        state["reason"] = str(state.get("reason", ""))
        if "should_query_transform" in state and state["should_query_transform"] is not None:
            state["should_query_transform"] = bool(state["should_query_transform"])
        if "query_transform_reason" in state:
            state["query_transform_reason"] = str(state.get("query_transform_reason", ""))
        return state

    def _matches(self, conditions: dict[str, Any], signal_state: dict[str, Any], ambiguity_type: str) -> bool:
        for field, expected in conditions.items():
            actual = ambiguity_type if field == "ambiguity_type" else signal_state.get(field)
            if isinstance(expected, list):
                if actual not in expected:
                    return False
            else:
                if actual != expected:
                    return False
        return True
