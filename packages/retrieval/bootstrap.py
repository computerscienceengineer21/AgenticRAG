"""Register retrieval strategies without touching global app wiring."""

from packages.core.registry import StrategyRegistry
from packages.retrieval.strategies import DenseRetrieval, HybridRetrieval, SparseRetrieval
from packages.retrieval.strategies.dense_bge_m3 import BgeM3DenseRetrieval


def register_retrieval_strategies(registry: StrategyRegistry) -> None:
    """Register dense, sparse, and hybrid retrieval strategies."""
    registry.register_strategy("retrieval", "dense", DenseRetrieval, override=True)
    registry.register_strategy("retrieval", "dense_bge_m3", BgeM3DenseRetrieval, override=True)
    registry.register_strategy("retrieval", "sparse", SparseRetrieval, override=True)
    registry.register_strategy("retrieval", "hybrid", HybridRetrieval, override=True)
