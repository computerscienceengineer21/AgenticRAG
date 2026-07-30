"""Deep research agent.

Escalation path for queries that normal single-pass RAG could not answer.
Iteratively decomposes the question, retrieves per sub-question, reflects on
what is still missing, and finally derives an answer from the accumulated
evidence.

The package defines its own prompts. It never modifies, wraps, or re-renders
the prompts owned by :mod:`packages.generation.strategies.generation`,
:mod:`packages.orchestration.planner`, or the query-transform prompt registry.
"""

from packages.deep_research.agent import DeepResearchAgent
from packages.deep_research.config import DeepResearchRuntimeConfig
from packages.deep_research.schemas import (
    DeepPlan,
    DeepReflection,
    DeepResearchReport,
    DeepSynthesis,
    HopRecord,
    SubQuestion,
)

__all__ = [
    "DeepPlan",
    "DeepReflection",
    "DeepResearchAgent",
    "DeepResearchReport",
    "DeepResearchRuntimeConfig",
    "DeepSynthesis",
    "HopRecord",
    "SubQuestion",
]
