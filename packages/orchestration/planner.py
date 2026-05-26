"""Planner agent for building execution plans."""

from pathlib import Path
import structlog
from typing import Any, List, Optional
import os

from packages.core.agents.base import BaseAgent
from packages.core.agents.capability import AgentCapability
from packages.core.context import ExecutionContext
from packages.core.metrics import MetricsCollector
from packages.core.registry import ToolRegistry
from packages.ingestion.decisioning import (
    DocumentClassifierEngine,
    IngestionPolicyRouter,
    detect_document_features,
)
from packages.ingestion.tools.document_analysis import (
    DetectDocumentFeaturesTool,
    InferPdfTextualityTool,
    SummarizeRoutingSignalsTool,
)
from packages.orchestration.tools.ingestion_strategy_selector import (
    LLMSelectIngestionStrategiesTool,
)
from packages.orchestration.decision_engine import DecisionEngine
from packages.orchestration.execution_plan import ExecutionPlan, ExecutionMode
from packages.orchestration.feedback_manager import FeedbackManager
from packages.orchestration.workflow_context import WorkflowContext
from packages.shared.types import AgentInput, AgentResult, Document, Query

logger = structlog.get_logger(__name__)


class PlannerAgent(BaseAgent):
    """
    Planner agent responsible for building execution plans.
    
    The planner:
    - Analyzes queries and requirements
    - Selects appropriate pipeline
    - Optimizes execution strategy
    - Performs adaptive routing
    - Learns from feedback
    
    This is a critical component that determines how queries
    and ingestion tasks are executed.
    """

    def __init__(
        self,
        decision_engine: DecisionEngine,
        tool_registry: ToolRegistry,
        feedback_manager: Optional[FeedbackManager] = None,
        metrics_collector: Optional[MetricsCollector] = None,
    ) -> None:
        """
        Initialize the planner agent.
        
        Args:
            decision_engine: Decision engine for routing
            tool_registry: Registry of available tools
            feedback_manager: Optional feedback manager
            metrics_collector: Optional metrics collector
        """
        capabilities = [
            AgentCapability(
                name="query_planning",
                supported_tasks=["plan_query", "optimize_execution"],
            ),
            AgentCapability(
                name="ingestion_planning",
                supported_tasks=["plan_ingestion", "select_pipeline"],
            ),
        ]
        
        super().__init__(
            name="PlannerAgent",
            capabilities=capabilities,
            tool_registry=tool_registry,
            metrics_collector=metrics_collector,
        )
        
        self.decision_engine = decision_engine
        self.feedback_manager = feedback_manager
        self.classifier = DocumentClassifierEngine()
        policy_path = Path("configs/ingestion_dynamic.yaml")
        if not policy_path.exists():
            project_root = Path(__file__).resolve().parents[2]
            candidate = project_root / "configs" / "ingestion_dynamic.yaml"
            if candidate.exists():
                policy_path = candidate
        self.router = IngestionPolicyRouter(str(policy_path))
        self._register_ingestion_tools(tool_registry)

    def _register_ingestion_tools(self, tool_registry: ToolRegistry) -> None:
        # Planner registers its own analysis tools.
        for tool in (
            DetectDocumentFeaturesTool(),
            InferPdfTextualityTool(),
            SummarizeRoutingSignalsTool(),
            LLMSelectIngestionStrategiesTool(),
        ):
            if not tool_registry.contains(tool.name):
                tool_registry.register_tool(tool)

    async def _execute_internal(
        self,
        input_data: AgentInput,
        context: ExecutionContext,
        tool: Optional[Any],
    ) -> AgentResult:
        """
        Internal execution logic for planner.
        
        Args:
            input_data: Input data
            context: Execution context
            tool: Selected tool
            
        Returns:
            AgentResult with execution plan
        """
        # TODO: Implement actual planning logic
        self.logger.info("planner_execution", input_type=type(input_data.data).__name__)
        
        # Placeholder implementation
        plan = ExecutionPlan()
        
        return AgentResult(
            success=True,
            data=plan,
            metadata={"planner": "default"},
        )

    async def build_execution_plan(
        self,
        query: Query,
        workflow_context: WorkflowContext,
        context: ExecutionContext,
    ) -> ExecutionPlan:
        """
        Build an execution plan for a query.
        
        This method:
        1. Analyzes the query
        2. Selects appropriate pipeline
        3. Determines execution steps
        4. Estimates cost and latency
        5. Optimizes execution order
        
        Args:
            query: User query
            workflow_context: Workflow context
            context: Execution context
            
        Returns:
            ExecutionPlan for query execution
        """
        self.logger.info("building_query_plan", query_id=query.id)
        
        # Create execution plan
        plan = ExecutionPlan(execution_mode=ExecutionMode.ASYNC)
        
        # TODO: Implement intelligent planning logic
        # For now, create a simple linear plan
        
        # Step 1: Query transformation
        plan.add_step(
            agent_name="QueryTransformAgent",
            input_data={"query": query.text},
            parameters={"strategy": "multi_query"},
        )
        
        # Step 2: Retrieval
        retrieval_step = plan.add_step(
            agent_name="RetrievalAgent",
            input_data={"query": query.text},
            parameters={"strategy": "hybrid", "top_k": 10},
        )
        
        # Step 3: Reranking
        rerank_step = plan.add_step(
            agent_name="ReRankingAgent",
            input_data={},
            dependencies=[retrieval_step.step_id],
            parameters={"strategy": "cross_encoder"},
        )
        
        # Step 4: Generation
        plan.add_step(
            agent_name="GenerationAgent",
            input_data={"query": query.text},
            dependencies=[rerank_step.step_id],
            parameters={"strategy": "standard"},
        )
        
        # Estimate cost and latency
        plan.estimated_cost = await self._estimate_cost(plan)
        plan.estimated_latency = await self._estimate_latency(plan)
        
        self.logger.info(
            "query_plan_built",
            plan_id=plan.plan_id,
            steps=len(plan.steps),
            estimated_cost=plan.estimated_cost,
            estimated_latency=plan.estimated_latency,
        )
        
        return plan

    async def build_ingestion_plan(
        self,
        documents: List[Any],
        workflow_context: WorkflowContext,
        context: ExecutionContext,
    ) -> ExecutionPlan:
        """
        Build an execution plan for document ingestion.
        
        Args:
            documents: Documents to ingest
            workflow_context: Workflow context
            context: Execution context
            
        Returns:
            ExecutionPlan for ingestion
        """
        self.logger.info("building_ingestion_plan", num_documents=len(documents))

        if not documents:
            raise ValueError("No documents provided for ingestion planning")

        # Normalize supported input shape from API route.
        normalized_docs: List[Document] = []
        for item in documents:
            if isinstance(item, Document):
                normalized_docs.append(item)

        if not normalized_docs:
            raise ValueError("Ingestion planner expects List[Document]")

        primary = normalized_docs[0]
        source_path = primary.source or (
            primary.metadata.get("path") if isinstance(primary.metadata, dict) else None
        )
        if not source_path:
            raise ValueError("Document source path is required for ingestion planning")

        features = detect_document_features(str(source_path))
        cls = self.classifier.classify(features)
        routing = self.router.route(features, cls)
        parser_chain = list(routing.parser_candidates) + list(routing.fallback_chain)
        chunker_chain = list(routing.chunker_candidates)

        # ---- Agentic planner step: use tools to gather signals before selecting.
        features_tool = self.tool_registry.get_tool("detect_document_features")
        pdf_text_tool = self.tool_registry.get_tool("infer_pdf_textuality")
        summarize_tool = self.tool_registry.get_tool("summarize_routing_signals")

        raw_features = features_tool.run(path=str(source_path))
        pdf_textuality = pdf_text_tool.run(path=str(source_path)) if raw_features.get("extension") == "pdf" else {}
        signals = summarize_tool.run(features=raw_features, pdf_textuality=pdf_textuality)

        # Strategy selection stays in planner: choose first viable candidate; allow signal-based override.
        selected_parser = parser_chain[0] if parser_chain else "unstructured"
        selected_chunker = chunker_chain[0] if chunker_chain else "fixed"

        if signals.get("pdf_is_textual") is False and "pytesseract" in parser_chain:
            selected_parser = "pytesseract"
        if cls.category == "financial_report" and "structure_aware" in chunker_chain:
            selected_chunker = "structure_aware"

        # Optional agentic loop: LLM proposes selection, planner validates against candidates.
        planner_mode = os.environ.get("INGESTION_PLANNER_MODE", "heuristic").lower()
        llm_decision = None
        if planner_mode in ("llm", "agentic"):
            try:
                llm_tool = self.tool_registry.get_tool("llm_select_ingestion_strategies")
                llm_decision = llm_tool.run(
                    document_path=str(source_path),
                    document_category=cls.category,
                    signals=signals,
                    parser_candidates=parser_chain,
                    chunker_candidates=chunker_chain,
                )
                proposed_parser = llm_decision.get("parser_strategy")
                proposed_chunker = llm_decision.get("chunking_strategy")
                if proposed_parser in parser_chain:
                    selected_parser = proposed_parser
                if proposed_chunker in chunker_chain:
                    selected_chunker = proposed_chunker
            except Exception as exc:
                self.logger.warning("llm_planner_unavailable_falling_back", error=str(exc))

        self.logger.info(
            "ingestion_execution_plan_created",
            source_path=str(source_path),
            document_category=cls.category,
            classification_confidence=cls.confidence,
            parser_chain=parser_chain,
            chunker_chain=chunker_chain,
            selected_parser=selected_parser,
            selected_chunker=selected_chunker,
            require_ocr=routing.require_ocr,
            table_mode=routing.table_mode,
            multimodal_mode=routing.multimodal_mode,
            planner_tools_used=[features_tool.name, pdf_text_tool.name, summarize_tool.name],
            planner_signals=signals,
            llm_decision=llm_decision,
        )

        # Create execution plan
        plan = ExecutionPlan(execution_mode=ExecutionMode.ASYNC)

        # Step 1: Parsing
        parse_step = plan.add_step(
            agent_name="ParsingAgent",
            input_data={"documents": normalized_docs},
            parameters={"strategy": selected_parser},
        )

        # Step 2: Chunking
        chunk_step = plan.add_step(
            agent_name="ChunkingAgent",
            input_data={},
            dependencies=[parse_step.step_id],
            parameters={"strategy": selected_chunker, "chunk_size": 512},
        )
        
        # Step 3: Embedding
        embed_step = plan.add_step(
            agent_name="EmbeddingAgent",
            input_data={},
            dependencies=[chunk_step.step_id],
            parameters={"strategy": "bge_multilingual", "model_name": "BAAI/bge-m3"},
        )

        # Step 4: Persist to vector store (Qdrant)
        plan.add_step(
            agent_name="VectorStoreAgent",
            input_data={},
            dependencies=[embed_step.step_id],
            parameters={
                "backend": "qdrant",
                "qdrant_url": "http://localhost:6333",
                "qdrant_collection": "documents",
            },
        )
        
        plan.estimated_cost = await self._estimate_cost(plan)
        plan.estimated_latency = await self._estimate_latency(plan)
        
        self.logger.info(
            "ingestion_plan_built",
            plan_id=plan.plan_id,
            steps=len(plan.steps),
        )
        
        return plan

    async def select_pipeline(
        self,
        task_type: str,
        context: ExecutionContext,
    ) -> str:
        """
        Select appropriate pipeline for a task.
        
        Args:
            task_type: Type of task
            context: Execution context
            
        Returns:
            Pipeline name
        """
        # TODO: Use decision engine for intelligent selection
        self.logger.info("selecting_pipeline", task_type=task_type)
        
        pipeline = await self.decision_engine.select_pipeline(task_type, context)
        return pipeline

    async def optimize_execution(
        self,
        plan: ExecutionPlan,
        context: ExecutionContext,
    ) -> ExecutionPlan:
        """
        Optimize an execution plan.
        
        Args:
            plan: Execution plan to optimize
            context: Execution context
            
        Returns:
            Optimized execution plan
        """
        self.logger.info("optimizing_plan", plan_id=plan.plan_id)
        
        # TODO: Implement optimization logic
        # - Parallelize independent steps
        # - Batch similar operations
        # - Cache intermediate results
        # - Select optimal strategies
        
        return plan

    async def adaptive_routing(
        self,
        query: Query,
        context: ExecutionContext,
    ) -> str:
        """
        Perform adaptive routing based on query characteristics.
        
        Args:
            query: User query
            context: Execution context
            
        Returns:
            Route name
        """
        self.logger.info("adaptive_routing", query_id=query.id)
        
        # TODO: Implement adaptive routing logic
        # - Analyze query complexity
        # - Consider user preferences
        # - Use historical performance data
        # - Apply learned policies
        
        return "default_route"

    async def _estimate_cost(self, plan: ExecutionPlan) -> float:
        """
        Estimate execution cost.
        
        Args:
            plan: Execution plan
            
        Returns:
            Estimated cost
        """
        # TODO: Implement cost estimation
        # - LLM API costs
        # - Compute costs
        # - Storage costs
        
        return 0.0

    async def _estimate_latency(self, plan: ExecutionPlan) -> float:
        """
        Estimate execution latency.
        
        Args:
            plan: Execution plan
            
        Returns:
            Estimated latency in milliseconds
        """
        # TODO: Implement latency estimation
        # - Historical data
        # - Model inference times
        # - Network latency
        
        return 1000.0
