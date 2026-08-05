"""
QueryTransform tool implementations.

Each tool has a single responsibility, a clean interface, and is
independently testable.  Tools are registered in the ToolRegistry
and discovered by the QueryTransformPlanner at runtime.

Public exports:
    BaseTool                  — abstract base every tool must extend
    ToolRegistry (re-export)  — for convenience
    All concrete tool classes
"""

from packages.retrieval.query_transform.tools.base import BaseTool
from packages.retrieval.query_transform.tools.ambiguity_detection import AmbiguityDetectionTool
from packages.retrieval.query_transform.tools.query_rewrite import QueryRewriteTool
from packages.retrieval.query_transform.tools.query_expansion import QueryExpansionTool
from packages.retrieval.query_transform.tools.keyword_generation import KeywordGenerationTool
from packages.retrieval.query_transform.tools.semantic_expansion import SemanticExpansionTool
from packages.retrieval.query_transform.tools.decomposition import DecompositionTool
from packages.retrieval.query_transform.tools.entity_extraction import EntityExtractionTool
from packages.retrieval.query_transform.tools.temporal_constraint import TemporalConstraintTool
from packages.retrieval.query_transform.tools.metadata_inference import MetadataInferenceTool
from packages.retrieval.query_transform.tools.retrieval_planning import RetrievalPlanningTool
from packages.retrieval.query_transform.tools.retrieval_strategy import RetrievalStrategyTool
from packages.retrieval.query_transform.tools.hyde import HyDETool
from packages.retrieval.query_transform.tools.synonym_expansion import SynonymExpansionTool
from packages.retrieval.query_transform.tools.acronym_expansion import AcronymExpansionTool

__all__ = [
    "BaseTool",
    "AmbiguityDetectionTool",
    "QueryRewriteTool",
    "QueryExpansionTool",
    "KeywordGenerationTool",
    "SemanticExpansionTool",
    "DecompositionTool",
    "EntityExtractionTool",
    "TemporalConstraintTool",
    "MetadataInferenceTool",
    "RetrievalPlanningTool",
    "RetrievalStrategyTool",
    "HyDETool",
    "SynonymExpansionTool",
    "AcronymExpansionTool",
]
