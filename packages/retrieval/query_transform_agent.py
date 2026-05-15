"""
Backward-compatible re-export shim.

The QueryTransformAgent has been moved to the
``packages.retrieval.query_transform`` package.

This module re-exports the public surface so that existing imports
(e.g. in di_container.py) continue to work without modification.
"""

from packages.retrieval.query_transform.agent import QueryTransformAgent
from packages.retrieval.query_transform.schemas import (
    QueryTransformConfig,
    QueryTransformInput,
    QueryTransformOutput,
)

__all__ = [
    "QueryTransformAgent",
    "QueryTransformConfig",
    "QueryTransformInput",
    "QueryTransformOutput",
]
