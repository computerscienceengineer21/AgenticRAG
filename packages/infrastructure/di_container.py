"""
Dependency injection container.

Wires all platform components together.
Observability is a first-class concern:
  - ObservabilityModule provides the ObservabilityManager singleton.
  - CoreModule uses Phoenix-backed TraceManager and OTel MetricsCollector
    when observability is enabled; falls back to in-memory stubs otherwise.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Optional

import os
from pathlib import Path
from typing import Optional

import structlog
import yaml
from injector import Injector, Module, provider, singleton

from packages.core.metrics import InMemoryMetricsCollector, MetricsCollector
from packages.core.registry import StrategyRegistry, ToolRegistry
from packages.generation.evaluation_agent import EvaluationAgent
from packages.generation.generation_agent import GenerationAgent
from packages.ingestion.chunking_agent import ChunkingAgent
from packages.ingestion.embedding_agent import EmbeddingAgent
from packages.ingestion.sparse_index_agent import SparseIndexAgent
from packages.ingestion.vector_store_agent import VectorStoreAgent
from packages.ingestion.parsing_agent import ParsingAgent
from packages.observability.config import ObservabilityConfig, load_observability_config
from packages.observability.evaluation.async_query_evaluator import AsyncQueryEvaluator
from packages.observability.evaluation.dataset_generator import DatasetGenerator
from packages.observability.evaluation.pipeline import EvaluationPipeline
from packages.observability.experiments.tracker import ExperimentTracker
from packages.observability.manager import ObservabilityManager, setup_observability
from packages.observability.metrics.otel_metrics import OTelMetricsCollector
from packages.observability.tracing.phoenix_trace_manager import PhoenixTraceManager
from packages.orchestration.decision_engine import DecisionEngine
from packages.orchestration.feedback_manager import DecisionTreeTrainer, FeedbackManager
from packages.orchestration.orchestrator import GlobalOrchestrator
from packages.orchestration.planner import PlannerAgent
from packages.orchestration.runtime_state import InMemoryStateStore, RuntimeStateStore
from packages.orchestration.trace_manager import InMemoryTraceManager, TraceManager
from packages.deep_research.agent import DeepResearchAgent
from packages.table_query.agent import TableQueryAgent
from packages.deep_research.config import DeepResearchRuntimeConfig
from packages.retrieval.query_transform.agent import QueryTransformAgent
from packages.retrieval.query_transform.factory import QueryTransformAgentFactory
from packages.retrieval.query_transform.schemas import QueryTransformConfig
from packages.retrieval.reranking_agent import ReRankingAgent
from packages.retrieval.retrieval_agent import RetrievalAgent
from scripts.register_strategies import register_all_strategies
from packages.shared.config import Settings, get_settings

logger = structlog.get_logger(__name__)

# ---------------------------------------------------------------------------
# Config loaders
# ---------------------------------------------------------------------------

_DEFAULT_QT_CONFIG = (
    Path(__file__).parent.parent.parent / "configs" / "query_transform_default.yaml"
)


def _load_qt_config(path: Optional[str] = None) -> "QueryTransformConfig":  # type: ignore[name-defined]
    """Load QueryTransformConfig from YAML file."""
    from packages.retrieval.query_transform.schemas import QueryTransformConfig

    config_path = Path(path or os.environ.get("QT_CONFIG_PATH", str(_DEFAULT_QT_CONFIG)))
    if config_path.exists():
        with open(config_path) as f:
            data = yaml.safe_load(f)
        logger.info("qt_config_loaded", path=str(config_path))
        return QueryTransformConfig(**data)
    logger.warning("qt_config_not_found_using_defaults", path=str(config_path))
    from packages.retrieval.query_transform.schemas import QueryTransformConfig
    return QueryTransformConfig(tools=[])


# ---------------------------------------------------------------------------
# Observability Module
# ---------------------------------------------------------------------------


class ObservabilityModule(Module):
    """
    Provides all observability infrastructure.

    Wires:
      - ObservabilityConfig (from YAML)
      - ObservabilityManager (singleton, bootstraps OTel + Phoenix)
      - PhoenixTraceManager (replaces InMemoryTraceManager)
      - OTelMetricsCollector (replaces InMemoryMetricsCollector)
      - DatasetGenerator
      - ExperimentTracker
    """

    @provider
    @singleton
    def provide_observability_config(self) -> ObservabilityConfig:
        """Load observability config from YAML."""
        return load_observability_config()

    @provider
    @singleton
    def provide_observability_manager(
        self,
        obs_config: ObservabilityConfig,
    ) -> ObservabilityManager:
        """Bootstrap and return the ObservabilityManager singleton."""
        manager = setup_observability(obs_config)
        logger.info("observability_manager_provided")
        return manager

    @provider
    @singleton
    def provide_trace_manager(
        self,
        obs_manager: ObservabilityManager,
    ) -> TraceManager:
        """
        Provide Phoenix-backed TraceManager.

        Falls back to InMemoryTraceManager if tracing is disabled.
        """
        if obs_manager.config.tracing.enabled and obs_manager.config.phoenix.enabled:
            logger.info("using_phoenix_trace_manager")
            return PhoenixTraceManager(obs_manager)
        logger.info("using_in_memory_trace_manager")
        return InMemoryTraceManager()

    @provider
    @singleton
    def provide_metrics_collector(
        self,
        obs_manager: ObservabilityManager,
    ) -> MetricsCollector:
        """
        Provide the singleton metrics collector managed by ObservabilityManager.
        """
        logger.info(
            "using_observability_manager_metrics_collector",
            backend=type(obs_manager.metrics).__name__,
        )
        return obs_manager.metrics

    @provider
    @singleton
    def provide_dataset_generator(
        self,
        obs_config: ObservabilityConfig,
    ) -> DatasetGenerator:
        """Provide dataset generator for evaluation dataset creation."""
        return DatasetGenerator(
            storage_path=obs_config.evaluation.dataset_storage_path,
            sample_rate=obs_config.evaluation.dataset_sample_rate,
        )

    @provider
    @singleton
    def provide_experiment_tracker(
        self,
        obs_config: ObservabilityConfig,
    ) -> ExperimentTracker:
        """Provide experiment tracker."""
        return ExperimentTracker(storage_path=obs_config.experiment.storage_path)

    @provider
    @singleton
    def provide_async_query_evaluator(
        self,
        obs_manager: ObservabilityManager,
        obs_config: ObservabilityConfig,
    ) -> AsyncQueryEvaluator:
        """Provide async per-query evaluator for live traffic."""
        return AsyncQueryEvaluator(obs_manager, obs_config)


# ---------------------------------------------------------------------------
# Core Module
# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# Config loaders
# ---------------------------------------------------------------------------

_DEFAULT_QT_CONFIG = (
    Path(__file__).parent.parent.parent / "configs" / "query_transform_default.yaml"
)


def _load_qt_config(path: Optional[str] = None) -> "QueryTransformConfig":  # type: ignore[name-defined]
    """Load QueryTransformConfig from YAML file."""
    from packages.retrieval.query_transform.schemas import QueryTransformConfig

    config_path = Path(path or os.environ.get("QT_CONFIG_PATH", str(_DEFAULT_QT_CONFIG)))
    if config_path.exists():
        with open(config_path) as f:
            data = yaml.safe_load(f)
        logger.info("qt_config_loaded", path=str(config_path))
        return QueryTransformConfig(**data)
    logger.warning("qt_config_not_found_using_defaults", path=str(config_path))
    from packages.retrieval.query_transform.schemas import QueryTransformConfig
    return QueryTransformConfig(tools=[])


# ---------------------------------------------------------------------------
# Observability Module
# ---------------------------------------------------------------------------


class ObservabilityModule(Module):
    """
    Provides all observability infrastructure.

    Wires:
      - ObservabilityConfig (from YAML)
      - ObservabilityManager (singleton, bootstraps OTel + Phoenix)
      - PhoenixTraceManager (replaces InMemoryTraceManager)
      - OTelMetricsCollector (replaces InMemoryMetricsCollector)
      - DatasetGenerator
      - ExperimentTracker
    """

    @provider
    @singleton
    def provide_observability_config(self) -> ObservabilityConfig:
        """Load observability config from YAML."""
        return load_observability_config()

    @provider
    @singleton
    def provide_observability_manager(
        self,
        obs_config: ObservabilityConfig,
    ) -> ObservabilityManager:
        """Bootstrap and return the ObservabilityManager singleton."""
        manager = setup_observability(obs_config)
        logger.info("observability_manager_provided")
        return manager

    @provider
    @singleton
    def provide_trace_manager(
        self,
        obs_manager: ObservabilityManager,
    ) -> TraceManager:
        """
        Provide Phoenix-backed TraceManager.

        Falls back to InMemoryTraceManager if tracing is disabled.
        """
        if obs_manager.config.tracing.enabled and obs_manager.config.phoenix.enabled:
            logger.info("using_phoenix_trace_manager")
            return PhoenixTraceManager(obs_manager)
        logger.info("using_in_memory_trace_manager")
        return InMemoryTraceManager()

    @provider
    @singleton
    def provide_metrics_collector(
        self,
        obs_manager: ObservabilityManager,
    ) -> MetricsCollector:
        """
        Provide OTel-backed MetricsCollector.

        Falls back to InMemoryMetricsCollector if metrics are disabled.
        """
        if obs_manager.config.metrics.enabled and obs_manager.config.phoenix.enabled:
            logger.info("using_otel_metrics_collector")
            return OTelMetricsCollector(obs_manager.config)
        logger.info("using_in_memory_metrics_collector")
        return InMemoryMetricsCollector()

    @provider
    @singleton
    def provide_dataset_generator(
        self,
        obs_config: ObservabilityConfig,
    ) -> DatasetGenerator:
        """Provide dataset generator for evaluation dataset creation."""
        return DatasetGenerator(
            storage_path=obs_config.evaluation.dataset_storage_path,
            sample_rate=obs_config.evaluation.dataset_sample_rate,
        )

    @provider
    @singleton
    def provide_experiment_tracker(
        self,
        obs_config: ObservabilityConfig,
    ) -> ExperimentTracker:
        """Provide experiment tracker."""
        return ExperimentTracker(storage_path=obs_config.experiment.storage_path)

    @provider
    @singleton
    def provide_async_query_evaluator(
        self,
        obs_manager: ObservabilityManager,
        obs_config: ObservabilityConfig,
    ) -> AsyncQueryEvaluator:
        """Provide async per-query evaluator for live traffic."""
        return AsyncQueryEvaluator(obs_manager, obs_config)


# ---------------------------------------------------------------------------
# Core Module
# ---------------------------------------------------------------------------

# Default config path — override via QT_CONFIG_PATH env var
_DEFAULT_QT_CONFIG = (
    Path(__file__).parent.parent.parent / "configs" / "query_transform_default.yaml"
)


def _load_qt_config(path: Optional[str] = None) -> QueryTransformConfig:
    """Load QueryTransformConfig from YAML; OLLAMA_* in .env override llm.base_url/model."""
    get_settings()
    config_path = Path(path or os.environ.get("QT_CONFIG_PATH", str(_DEFAULT_QT_CONFIG)))
    if config_path.exists():
        with open(config_path) as f:
            data = yaml.safe_load(f) or {}
        llm = data.setdefault("llm", {})
        if base_url := os.environ.get("OLLAMA_BASE_URL"):
            llm["base_url"] = base_url
        if model := os.environ.get("OLLAMA_MODEL"):
            llm["model"] = model
        logger.info(
            "qt_config_loaded",
            path=str(config_path),
            ollama_base_url=llm.get("base_url"),
            ollama_model=llm.get("model"),
        )
        return QueryTransformConfig(**data)
    logger.warning("qt_config_not_found_using_defaults", path=str(config_path))
    return QueryTransformConfig(tools=[])


class CoreModule(Module):
    """Core dependency injection module."""

    @provider
    @singleton
    def provide_settings(self) -> Settings:
        """Provide settings."""
        return get_settings()

    @provider
    @singleton
    def provide_tool_registry(self) -> ToolRegistry:
        """Provide tool registry."""
        return ToolRegistry()

    @provider
    @singleton
    def provide_strategy_registry(self) -> StrategyRegistry:
        """Provide strategy registry."""
        registry = StrategyRegistry()

        # Register all strategies
        register_all_strategies(registry)

        logger.info("strategy_registry_initialized")
        return registry

    @provider
    @singleton
    def provide_state_store(self) -> RuntimeStateStore:
        """Provide runtime state store."""
        return InMemoryStateStore()


# ---------------------------------------------------------------------------
# Orchestration Module
# ---------------------------------------------------------------------------


class OrchestrationModule(Module):
    """Orchestration dependency injection module."""

    @provider
    @singleton
    def provide_decision_engine(self) -> DecisionEngine:
        """Provide decision engine."""
        return DecisionEngine()

    @provider
    @singleton
    def provide_feedback_manager(self) -> FeedbackManager:
        """Provide feedback manager."""
        return FeedbackManager()

    @provider
    @singleton
    def provide_decision_tree_trainer(
        self,
        feedback_manager: FeedbackManager,
    ) -> DecisionTreeTrainer:
        """Provide decision tree trainer."""
        return DecisionTreeTrainer(feedback_manager)

    @provider
    @singleton
    def provide_planner_agent(
        self,
        decision_engine: DecisionEngine,
        tool_registry: ToolRegistry,
        feedback_manager: FeedbackManager,
        metrics_collector: MetricsCollector,
    ) -> PlannerAgent:
        """Provide planner agent."""
        return PlannerAgent(
            decision_engine=decision_engine,
            tool_registry=tool_registry,
            feedback_manager=feedback_manager,
            metrics_collector=metrics_collector,
        )

    @provider
    @singleton
    def provide_global_orchestrator(
        self,
        planner: PlannerAgent,
        decision_engine: DecisionEngine,
        state_store: RuntimeStateStore,
        metrics_collector: MetricsCollector,
        trace_manager: TraceManager,
        parsing_agent: ParsingAgent,
        chunking_agent: ChunkingAgent,
        embedding_agent: EmbeddingAgent,
        vector_store_agent: VectorStoreAgent,
        sparse_index_agent: SparseIndexAgent,
        retrieval_agent: RetrievalAgent,
        query_transform_agent: QueryTransformAgent,
        reranking_agent: ReRankingAgent,
        generation_agent: GenerationAgent,
        evaluation_agent: EvaluationAgent,
        deep_research_agent: DeepResearchAgent,
        table_query_agent: TableQueryAgent,
    ) -> GlobalOrchestrator:
        """Provide global orchestrator."""
        orchestrator = GlobalOrchestrator(
            planner=planner,
            decision_engine=decision_engine,
            state_store=state_store,
            metrics_collector=metrics_collector,
            trace_manager=trace_manager,
        )

        orchestrator.register_agent("ParsingAgent", parsing_agent)
        orchestrator.register_agent("ChunkingAgent", chunking_agent)
        orchestrator.register_agent("EmbeddingAgent", embedding_agent)
        orchestrator.register_agent("VectorStoreAgent", vector_store_agent)
        orchestrator.register_agent("SparseIndexAgent", sparse_index_agent)
        orchestrator.register_agent("RetrievalAgent", retrieval_agent)
        orchestrator.register_agent("QueryTransformAgent", query_transform_agent)
        orchestrator.register_agent("ReRankingAgent", reranking_agent)
        orchestrator.register_agent("GenerationAgent", generation_agent)
        orchestrator.register_agent("EvaluationAgent", evaluation_agent)
        orchestrator.register_agent("DeepResearchAgent", deep_research_agent)
        orchestrator.register_agent("TableQueryAgent", table_query_agent)

        logger.info("global_orchestrator_initialized")
        return orchestrator


# ---------------------------------------------------------------------------
# Agent Module
# ---------------------------------------------------------------------------


class AgentModule(Module):
    """Agent dependency injection module."""

    @provider
    def provide_parsing_agent(
        self,
        strategy_registry: StrategyRegistry,
        tool_registry: ToolRegistry,
        metrics_collector: MetricsCollector,
    ) -> ParsingAgent:
        """Provide parsing agent."""
        return ParsingAgent(strategy_registry, tool_registry, metrics_collector)

    @provider
    def provide_chunking_agent(
        self,
        strategy_registry: StrategyRegistry,
        tool_registry: ToolRegistry,
        metrics_collector: MetricsCollector,
    ) -> ChunkingAgent:
        """Provide chunking agent."""
        return ChunkingAgent(strategy_registry, tool_registry, metrics_collector)

    @provider
    def provide_embedding_agent(
        self,
        strategy_registry: StrategyRegistry,
        tool_registry: ToolRegistry,
        metrics_collector: MetricsCollector,
    ) -> EmbeddingAgent:
        """Provide embedding agent."""
        return EmbeddingAgent(strategy_registry, tool_registry, metrics_collector)

    @provider
    def provide_vector_store_agent(
        self,
        tool_registry: ToolRegistry,
        metrics_collector: MetricsCollector,
    ) -> VectorStoreAgent:
        """Provide vector store persistence agent."""
        return VectorStoreAgent(tool_registry, metrics_collector)

    @provider
    def provide_sparse_index_agent(
        self,
        tool_registry: ToolRegistry,
        metrics_collector: MetricsCollector,
    ) -> SparseIndexAgent:
        """Provide Elasticsearch sparse index agent."""
        return SparseIndexAgent(tool_registry, metrics_collector)

    @provider
    def provide_retrieval_agent(
        self,
        strategy_registry: StrategyRegistry,
        tool_registry: ToolRegistry,
        metrics_collector: MetricsCollector,
    ) -> RetrievalAgent:
        """Provide retrieval agent."""
        return RetrievalAgent(strategy_registry, tool_registry, metrics_collector)

    @provider
    def provide_table_query_agent(
        self,
        qt_config: QueryTransformConfig,
        tool_registry: ToolRegistry,
        metrics_collector: MetricsCollector,
    ) -> TableQueryAgent:
        """Provide the table query agent.

        Shares the query-transform LLM provider config so switching providers
        stays a single knob.
        """
        return TableQueryAgent(
            llm_config=qt_config.llm,
            tool_registry=tool_registry,
            metrics_collector=metrics_collector,
        )

    @provider
    def provide_deep_research_agent(
        self,
        retrieval_agent: RetrievalAgent,
        reranking_agent: ReRankingAgent,
        table_query_agent: TableQueryAgent,
        qt_config: QueryTransformConfig,
        tool_registry: ToolRegistry,
        metrics_collector: MetricsCollector,
    ) -> DeepResearchAgent:
        """Provide the deep research escalation agent.

        Shares the query-transform LLM provider config so switching providers
        stays a single knob, and reuses the retrieval/reranking agents so every
        hop goes through the same tuned path as the normal pipeline.

        The table agent is injected too, so a hop can compute over a table rather
        than only search text — the loop's own planning prompt has always been able
        to ask for a total it had no way to obtain.
        """
        settings = get_settings().deep_research
        return DeepResearchAgent(
            retrieval_agent=retrieval_agent,
            reranking_agent=reranking_agent,
            llm_config=qt_config.llm,
            config=DeepResearchRuntimeConfig(
                max_depth=settings.max_depth,
                max_total_hops=settings.max_total_hops,
                breadth=settings.breadth,
                time_budget_s=settings.time_budget_s,
                sub_question_top_k=settings.sub_question_top_k,
                max_evidence_chunks=settings.max_evidence_chunks,
                stagnation_hops=settings.stagnation_hops,
            ),
            tool_registry=tool_registry,
            metrics_collector=metrics_collector,
            table_query_agent=table_query_agent,
        )

    @provider
    @singleton
    def provide_query_transform_config(self) -> QueryTransformConfig:
        """Load QueryTransformConfig from YAML."""
        return _load_qt_config()

    @provider
    @singleton
    def provide_query_transform_config(self) -> "QueryTransformConfig":  # type: ignore[name-defined]
        """Load QueryTransformConfig from YAML."""
        return _load_qt_config()

    @provider
    def provide_query_transform_agent(
        self,
        qt_config: QueryTransformConfig,
        tool_registry: ToolRegistry,
        metrics_collector: MetricsCollector,
    ) -> QueryTransformAgent:
        """
        Provide a fully-wired QueryTransformAgent.

        Tries to use the new factory-based agent; falls back to the
        legacy stub if the query_transform package is not available.
        """
        try:
            from packages.retrieval.query_transform.factory import (
                QueryTransformAgentFactory,
            )
            from packages.retrieval.query_transform.schemas import QueryTransformConfig

            qt_config = _load_qt_config()
            return QueryTransformAgentFactory.create(
                config=qt_config,
                platform_tool_registry=tool_registry,
                metrics_collector=metrics_collector,
            )
        except Exception as exc:
            logger.warning(
                "qt_factory_failed_using_stub",
                error=str(exc),
            )
            from packages.retrieval.query_transform_agent import QueryTransformAgent as LegacyQTA
            from packages.core.registry import StrategyRegistry as SR
            return LegacyQTA(SR(), tool_registry, metrics_collector)  # type: ignore[return-value]

    @provider
    def provide_reranking_agent(
        self,
        strategy_registry: StrategyRegistry,
        tool_registry: ToolRegistry,
        metrics_collector: MetricsCollector,
    ) -> ReRankingAgent:
        """Provide reranking agent."""
        return ReRankingAgent(strategy_registry, tool_registry, metrics_collector)

    @provider
    def provide_generation_agent(
        self,
        strategy_registry: StrategyRegistry,
        tool_registry: ToolRegistry,
        metrics_collector: MetricsCollector,
    ) -> GenerationAgent:
        """Provide generation agent."""
        return GenerationAgent(strategy_registry, tool_registry, metrics_collector)

    @provider
    def provide_evaluation_agent(
        self,
        strategy_registry: StrategyRegistry,
        tool_registry: ToolRegistry,
        metrics_collector: MetricsCollector,
    ) -> EvaluationAgent:
        """Provide evaluation agent."""
        return EvaluationAgent(strategy_registry, tool_registry, metrics_collector)


# ---------------------------------------------------------------------------
# Container factory
# ---------------------------------------------------------------------------


def create_injector() -> Injector:
    """
    Create and configure the dependency injection container.

    Module order matters — ObservabilityModule must come before CoreModule
    so that TraceManager and MetricsCollector bindings are resolved first.

    Returns:
        Configured Injector instance.
    """
    injector = Injector([
        ObservabilityModule(),
        CoreModule(),
        OrchestrationModule(),
        AgentModule(),
    ])
    logger.info("dependency_injection_container_created")
    return injector


# Global injector instance
_injector: Optional[Injector] = None


def get_injector() -> Injector:
    """
    Get the global injector instance (lazy singleton).

    Returns:
        Global Injector instance.
    """
    global _injector
    if _injector is None:
        _injector = create_injector()
    return _injector
