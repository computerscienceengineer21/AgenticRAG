"""Dependency injection container using injector."""

import structlog
from injector import Injector, Module, provider, singleton

from packages.core.metrics import InMemoryMetricsCollector, MetricsCollector
from packages.core.registry import StrategyRegistry, ToolRegistry
from packages.generation.evaluation_agent import EvaluationAgent
from packages.generation.generation_agent import GenerationAgent
from packages.ingestion.chunking_agent import ChunkingAgent
from packages.ingestion.embedding_agent import EmbeddingAgent
from packages.ingestion.parsing_agent import ParsingAgent
from packages.orchestration.decision_engine import DecisionEngine
from packages.orchestration.feedback_manager import DecisionTreeTrainer, FeedbackManager
from packages.orchestration.orchestrator import GlobalOrchestrator
from packages.orchestration.planner import PlannerAgent
from packages.orchestration.runtime_state import InMemoryStateStore, RuntimeStateStore
from packages.orchestration.trace_manager import InMemoryTraceManager, TraceManager
from packages.retrieval.query_transform_agent import QueryTransformAgent
from packages.retrieval.reranking_agent import ReRankingAgent
from packages.retrieval.retrieval_agent import RetrievalAgent
from scripts.register_strategies import register_all_strategies
from packages.shared.config import Settings, get_settings

logger = structlog.get_logger(__name__)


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
    def provide_metrics_collector(self) -> MetricsCollector:
        """Provide metrics collector."""
        return InMemoryMetricsCollector()

    @provider
    @singleton
    def provide_trace_manager(self) -> TraceManager:
        """Provide trace manager."""
        return InMemoryTraceManager()

    @provider
    @singleton
    def provide_state_store(self) -> RuntimeStateStore:
        """Provide runtime state store."""
        return InMemoryStateStore()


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
        retrieval_agent: RetrievalAgent,
        query_transform_agent: QueryTransformAgent,
        reranking_agent: ReRankingAgent,
        generation_agent: GenerationAgent,
        evaluation_agent: EvaluationAgent,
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
        orchestrator.register_agent("RetrievalAgent", retrieval_agent)
        orchestrator.register_agent("QueryTransformAgent", query_transform_agent)
        orchestrator.register_agent("ReRankingAgent", reranking_agent)
        orchestrator.register_agent("GenerationAgent", generation_agent)
        orchestrator.register_agent("EvaluationAgent", evaluation_agent)
        
        logger.info("global_orchestrator_initialized")
        return orchestrator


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
    def provide_retrieval_agent(
        self,
        strategy_registry: StrategyRegistry,
        tool_registry: ToolRegistry,
        metrics_collector: MetricsCollector,
    ) -> RetrievalAgent:
        """Provide retrieval agent."""
        return RetrievalAgent(strategy_registry, tool_registry, metrics_collector)

    @provider
    def provide_query_transform_agent(
        self,
        strategy_registry: StrategyRegistry,
        tool_registry: ToolRegistry,
        metrics_collector: MetricsCollector,
    ) -> QueryTransformAgent:
        """Provide query transform agent."""
        return QueryTransformAgent(strategy_registry, tool_registry, metrics_collector)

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


def create_injector() -> Injector:
    """
    Create and configure the dependency injection container.
    
    Returns:
        Configured Injector instance
    """
    injector = Injector([
        CoreModule(),
        OrchestrationModule(),
        AgentModule(),
    ])
    
    logger.info("dependency_injection_container_created")
    return injector


# Global injector instance
_injector: Injector | None = None


def get_injector() -> Injector:
    """
    Get the global injector instance.
    
    Returns:
        Global Injector instance
    """
    global _injector
    if _injector is None:
        _injector = create_injector()
    return _injector
