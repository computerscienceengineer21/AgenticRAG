"""
QueryTransformAgent package.

Provides a production-grade, configuration-driven query transformation
pipeline for RAG systems. The agent analyzes user queries, classifies
retrieval intent, and produces structured retrieval plans — it does NOT
retrieve documents itself.

Public surface:
    QueryTransformAgent   — the main agent class
    QueryTransformInput   — structured input model
    QueryTransformOutput  — structured output model
    QueryTransformConfig  — YAML/dict-driven configuration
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
