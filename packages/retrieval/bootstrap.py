"""Register retrieval strategies without touching global app wiring."""

from packages.core.registry import StrategyRegistry
from packages.retrieval.strategies import HybridRetrieval, SparseRetrieval
from packages.retrieval.strategies.dense_bge_m3 import BgeM3DenseRetrieval
from packages.retrieval.strategies.dense_qdrant import QdrantDenseRetrieval


def register_retrieval_strategies(registry: StrategyRegistry) -> None:
    """Register durable dense, sparse, and hybrid retrieval strategies."""
    registry.register_strategy("retrieval", "dense", QdrantDenseRetrieval, override=True)
    registry.register_strategy("retrieval", "dense_qdrant", QdrantDenseRetrieval, override=True)
    registry.register_strategy("retrieval", "dense_bge_m3", BgeM3DenseRetrieval, override=True)
    registry.register_strategy("retrieval", "sparse", SparseRetrieval, override=True)
    registry.register_strategy("retrieval", "hybrid", HybridRetrieval, override=True)
