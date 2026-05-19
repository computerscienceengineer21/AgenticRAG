"""Retrieval routing policy (decision tree) — lives in retrieval package only."""

from __future__ import annotations

from typing import Any, Dict, Optional


def resolve_retrieval_parameters(
    *,
    query_type: Optional[str] = None,
    document_type: Optional[str] = None,
    clarification_needed: bool = False,
    need_diversity: bool = False,
    overrides: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """
    Map (query_type, document_type) to retrieval parameters.

  Supported query_type values: fact, multi_hop, exploratory, ambiguous.
  Supported document_type values: structured, unstructured, large_corpus.
    """
    overrides = overrides or {}
    params: Dict[str, Any] = {
        "strategy": "hybrid",
        "fusion": "rrf",
        "alpha": 0.7,
        "top_k": 5,
        "use_mmr": False,
    }

    q = (query_type or "ambiguous").lower().replace("-", "_")
    d = (document_type or "unstructured").lower().replace("-", "_")

    if q == "fact":
        if d == "structured":
            params.update(strategy="sparse", fusion="alpha", alpha=0.15, top_k=3)
        elif d == "large_corpus":
            params.update(strategy="hybrid", fusion="rrf", top_k=3)
        else:
            params.update(strategy="dense", top_k=5)

    elif q == "multi_hop":
        if d == "structured":
            params.update(strategy="hybrid", fusion="rrf", top_k=5)
        elif d == "large_corpus":
            params.update(strategy="hybrid", fusion="rrf", top_k=8)
        else:
            params.update(strategy="hybrid", fusion="rrf", top_k=7)

    elif q == "exploratory":
        params["use_mmr"] = need_diversity
        if need_diversity:
            params.update(top_k=8, strategy="hybrid", fusion="alpha", alpha=0.7)
        else:
            params.update(top_k=5, strategy="hybrid", fusion="alpha", alpha=0.7)
        if d == "structured":
            params["top_k"] = min(params["top_k"], 6)
        elif d == "unstructured":
            params["top_k"] = max(params["top_k"], 7)
        elif d == "large_corpus":
            params["top_k"] = 7

    elif q == "ambiguous":
        if clarification_needed:
            params.update(strategy="dense", top_k=1)
        elif d == "structured":
            params.update(strategy="hybrid", fusion="rrf", top_k=5)
        elif d == "large_corpus":
            params.update(strategy="hybrid", fusion="rrf", top_k=6)
        else:
            params.update(strategy="hybrid", fusion="rrf", top_k=8)

    else:
        params.update(strategy="hybrid", fusion="rrf", top_k=5)

    params["top_k"] = min(int(params["top_k"]), 10)
    params.update(overrides)
    return params
