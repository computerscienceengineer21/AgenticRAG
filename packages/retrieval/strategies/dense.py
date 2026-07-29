"""Compatibility wrapper for default dense retrieval."""

from packages.retrieval.strategies.dense_qdrant import QdrantDenseRetrieval


class DenseRetrieval(QdrantDenseRetrieval):
    """Backward-compatible name for the default Qdrant-backed dense strategy."""
