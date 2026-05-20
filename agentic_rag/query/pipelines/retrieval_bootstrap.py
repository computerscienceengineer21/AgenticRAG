"""Bootstrap helpers for query retrieval stack."""

from packages.core.registry import StrategyRegistry
from packages.retrieval.bootstrap import register_retrieval_strategies


def bootstrap_query_retrieval(registry: StrategyRegistry) -> None:
    """Register query retrieval strategies on the provided registry."""
    register_retrieval_strategies(registry)
