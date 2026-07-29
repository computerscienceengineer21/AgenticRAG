"""Startup prewarming for retrieval and reranking models."""

from __future__ import annotations

from typing import Any, Dict, List

import structlog

from packages.orchestration.query_policy import QueryPolicyEngine
from packages.retrieval.reranking_strategies import (
    _CASCADE_STAGE_ONE_MODEL,
    prewarm_reranker_model,
)
from packages.retrieval.strategies.dense_qdrant import (
    _DEFAULT_MODEL,
    get_or_load_embedding_model,
)

logger = structlog.get_logger(__name__)


def build_prewarm_plan(
    *,
    embedding_model: str = _DEFAULT_MODEL,
    policy_path: str | None = None,
) -> Dict[str, List[str]]:
    engine = QueryPolicyEngine(policy_path)
    policy = engine.policy.get("policy", {})
    model_defaults = policy.get("reranker_models", {})

    reranker_models: list[str] = []
    for candidate in (
        _CASCADE_STAGE_ONE_MODEL,
        model_defaults.get("default", "bge-reranker-base"),
        model_defaults.get("large", "bge-reranker-large"),
        model_defaults.get("code", "code_aware"),
    ):
        model_name = str(candidate or "").strip()
        if model_name and model_name not in reranker_models:
            reranker_models.append(model_name)

    return {
        "embedding_models": [embedding_model],
        "reranker_models": reranker_models,
    }


def prewarm_models(
    *,
    embedding_model: str = _DEFAULT_MODEL,
    policy_path: str | None = None,
) -> Dict[str, Any]:
    plan = build_prewarm_plan(embedding_model=embedding_model, policy_path=policy_path)
    warmed: list[dict[str, str]] = []
    failed: list[dict[str, str]] = []

    for model_name in plan["embedding_models"]:
        try:
            get_or_load_embedding_model(model_name)
            warmed.append({"kind": "embedding", "model": model_name})
        except Exception as exc:
            failed.append({"kind": "embedding", "model": model_name, "error": str(exc)})

    for model_name in plan["reranker_models"]:
        try:
            backend = prewarm_reranker_model(model_name)
            warmed.append({"kind": backend, "model": model_name})
        except Exception as exc:
            failed.append({"kind": "reranker", "model": model_name, "error": str(exc)})

    summary = {
        "plan": plan,
        "warmed": warmed,
        "failed": failed,
    }
    logger.info(
        "model_prewarm_completed",
        warmed=len(warmed),
        failed=len(failed),
        models=[item["model"] for item in warmed],
    )
    return summary
