"""
QueryTransformAgentFactory — assembles a fully-wired QueryTransformAgent
from a QueryTransformConfig (loaded from YAML or dict).

This is the single place where:
  - LLM client is created
  - Prompt registry is initialised
  - All tools are instantiated and registered
  - Planner is created
  - Agent is assembled

Callers never need to know about internal wiring.

Usage::

    config = QueryTransformConfig(**yaml.safe_load(open("qt_config.yaml")))
    agent = QueryTransformAgentFactory.create(config, tool_registry, metrics)
"""

from __future__ import annotations

from typing import Optional

import structlog

from packages.core.metrics import MetricsCollector
from packages.core.registry import ToolRegistry
from packages.retrieval.query_transform.agent import QueryTransformAgent
from packages.retrieval.query_transform.llm.factory import LLMClientFactory
from packages.retrieval.query_transform.planner import QueryTransformPlanner
from packages.retrieval.query_transform.prompts.registry import PromptRegistry
from packages.retrieval.query_transform.prompts.renderer import PromptRenderer
from packages.retrieval.query_transform.schemas import QueryTransformConfig
from packages.retrieval.query_transform.tool_registry import QueryTransformToolRegistry
from packages.retrieval.query_transform.tools.acronym_expansion import AcronymExpansionTool
from packages.retrieval.query_transform.tools.ambiguity_detection import AmbiguityDetectionTool
from packages.retrieval.query_transform.tools.decomposition import DecompositionTool
from packages.retrieval.query_transform.tools.entity_extraction import EntityExtractionTool
from packages.retrieval.query_transform.tools.hyde import HyDETool
from packages.retrieval.query_transform.tools.keyword_generation import KeywordGenerationTool
from packages.retrieval.query_transform.tools.metadata_inference import MetadataInferenceTool
from packages.retrieval.query_transform.tools.query_expansion import QueryExpansionTool
from packages.retrieval.query_transform.tools.query_rewrite import QueryRewriteTool
from packages.retrieval.query_transform.tools.retrieval_planning import RetrievalPlanningTool
from packages.retrieval.query_transform.tools.retrieval_strategy import RetrievalStrategyTool
from packages.retrieval.query_transform.tools.semantic_expansion import SemanticExpansionTool
from packages.retrieval.query_transform.tools.synonym_expansion import SynonymExpansionTool
from packages.retrieval.query_transform.tools.temporal_constraint import TemporalConstraintTool

logger = structlog.get_logger(__name__)


class QueryTransformAgentFactory:
    """
    Assembles a fully-wired ``QueryTransformAgent`` from configuration.

    All built-in tools are registered automatically.  Custom tools can be
    added via ``extra_tools`` before the agent is created.
    """

    @classmethod
    def create(
        cls,
        config: QueryTransformConfig,
        platform_tool_registry: ToolRegistry,
        metrics_collector: Optional[MetricsCollector] = None,
    ) -> QueryTransformAgent:
        """
        Create a fully-wired QueryTransformAgent.

        Args:
            config:                  Agent configuration (from YAML or dict).
            platform_tool_registry:  Platform-level ToolRegistry (BaseAgent compat).
            metrics_collector:       Optional metrics backend.

        Returns:
            Ready-to-use QueryTransformAgent.
        """
        logger.info("building_query_transform_agent", llm_provider=config.llm.provider)

        # ---- LLM client -----------------------------------------------------
        llm_client = LLMClientFactory.create(config.llm)

        # ---- Prompt registry + renderer -------------------------------------
        prompt_registry = PromptRegistry(version=config.prompt_version)
        if config.prompt_overrides:
            prompt_registry.set_overrides(config.prompt_overrides)
        renderer = PromptRenderer()

        # ---- Shared constructor kwargs for all LLM-backed tools -------------
        shared = dict(
            llm_client=llm_client,
            prompt_registry=prompt_registry,
            prompt_renderer=renderer,
        )
        domain = config.domain_context
        ontology = config.ontology_terms

        # ---- Instantiate all built-in tools ---------------------------------
        all_tools = [
            AmbiguityDetectionTool(
                **shared,
                ambiguity_threshold=config.ambiguity_threshold,
            ),
            AcronymExpansionTool(**shared, domain_context=domain),
            QueryRewriteTool(
                **shared,
                max_queries=config.max_rewritten_queries,
                domain_context=domain,
            ),
            KeywordGenerationTool(
                **shared,
                max_queries=config.max_keyword_queries,
                domain_context=domain,
                ontology_terms=ontology,
            ),
            SemanticExpansionTool(
                **shared,
                max_queries=config.max_semantic_queries,
                domain_context=domain,
            ),
            SynonymExpansionTool(**shared, ontology_terms=ontology),
            QueryExpansionTool(),  # LLM-free, no shared kwargs
            DecompositionTool(
                **shared,
                max_queries=config.max_decomposed_queries,
                domain_context=domain,
            ),
            EntityExtractionTool(
                **shared,
                domain_context=domain,
                ontology_terms=ontology,
            ),
            TemporalConstraintTool(**shared),
            MetadataInferenceTool(**shared, domain_context=domain),
            HyDETool(**shared, domain_context=domain),
            RetrievalStrategyTool(
                **shared,
                default_strategy=config.default_retrieval_strategy,
            ),
            # Registered always, run only when the decision tree asks for it — it is
            # the one tool that needs a corpus digest, which only exists when a probe
            # pass ran ahead of this agent.
            RetrievalPlanningTool(
                **shared,
                max_steps=config.max_plan_steps,
                domain_context=domain,
            ),
        ]

        # ---- Build tool registry --------------------------------------------
        qt_registry = QueryTransformToolRegistry()
        qt_registry.register_many(all_tools)

        # ---- Planner --------------------------------------------------------
        planner = QueryTransformPlanner(
            tool_registry=qt_registry,
            config=config,
        )

        # ---- Agent ----------------------------------------------------------
        agent = QueryTransformAgent(
            planner=planner,
            config=config,
            tool_registry=platform_tool_registry,
            metrics_collector=metrics_collector,
        )

        logger.info(
            "query_transform_agent_built",
            num_tools=len(qt_registry),
            enabled_tools=[tc.name for tc in config.tools if tc.enabled],
        )
        return agent
