"""Global orchestrator for coordinating agent execution."""

from dataclasses import asdict, is_dataclass
import structlog
from typing import Any, Dict, List, Optional
from uuid import UUID

from packages.core.agents.base import BaseAgent
from packages.core.context import ExecutionContext
from packages.core.metrics import MetricsCollector
from packages.observability.attributes import SpanAttributes
from packages.observability.decorators import trace_pipeline
from packages.orchestration.decision_engine import DecisionEngine
from packages.orchestration.execution_plan import ExecutionPlan
from packages.orchestration.planner import PlannerAgent
from packages.orchestration.runtime_state import RuntimeStateStore
from packages.orchestration.workflow_context import WorkflowContext
from packages.orchestration.trace_manager import TraceManager
from packages.retrieval.corpus_store import InMemoryCorpusStore
from packages.shared.types import AgentInput, AgentResult, Chunk, ExecutionStatus, Query

logger = structlog.get_logger(__name__)


class GlobalOrchestrator:
    """
    Global orchestrator for coordinating all agent executions.
    
    Responsibilities:
    - Coordinate agent execution workflows
    - Manage execution plans
    - Handle query and ingestion pipelines
    - Maintain workflow state
    - Emit metrics and traces
    
    This is the main entry point for all RAG operations.
    """

    def __init__(
        self,
        planner: PlannerAgent,
        decision_engine: DecisionEngine,
        state_store: RuntimeStateStore,
        metrics_collector: Optional[MetricsCollector] = None,
        trace_manager: Optional[TraceManager] = None,
    ) -> None:
        """
        Initialize the global orchestrator.
        
        Args:
            planner: Planner agent for creating execution plans
            decision_engine: Decision engine for routing and selection
            state_store: State store for checkpointing
            metrics_collector: Optional metrics collector
            trace_manager: Optional trace manager
        """
        self.planner = planner
        self.decision_engine = decision_engine
        self.state_store = state_store
        self.metrics_collector = metrics_collector
        self.trace_manager = trace_manager
        self.logger = logger.bind(component="global_orchestrator")
        
        # Registry of available agents
        self._agents: Dict[str, BaseAgent] = {}

    def register_agent(self, name: str, agent: BaseAgent) -> None:
        """
        Register an agent with the orchestrator.
        
        Args:
            name: Agent name
            agent: Agent instance
        """
        self._agents[name] = agent
        self.logger.info("agent_registered", agent_name=name)

    def get_agent(self, name: str) -> Optional[BaseAgent]:
        """
        Get a registered agent by name.
        
        Args:
            name: Agent name
            
        Returns:
            Agent instance or None
        """
        return self._agents.get(name)

    @trace_pipeline(name="query_pipeline")
    async def execute_query(
        self,
        query: Query,
        context: Optional[ExecutionContext] = None,
    ) -> AgentResult:
        """
        Execute a query through the RAG pipeline.
        
        This is the main entry point for query execution:
        1. Create workflow context
        2. Build execution plan
        3. Execute plan steps
        4. Return results
        
        Args:
            query: User query
            context: Optional execution context
            
        Returns:
            AgentResult with query response
        """
        context = context or ExecutionContext()
        self.logger.info("query_execution_started", query_id=query.id)
        
        # Extract query metadata for routing attributes
        query_metadata = getattr(query, "metadata", {}) or {}
        query_type = query_metadata.get("query_type", "conceptual")
        query_confidence = query_metadata.get("confidence_score", 0.0)
        query_ambiguity = query_metadata.get("ambiguity_score", 0.0)
        retrieval_intent = query_metadata.get("retrieval_intent", "unknown")
        
        # Enrich the active span with routing metadata
        try:
            from opentelemetry import trace as _otel_trace
            import json as _json
            from packages.observability.attributes import SpanAttributes as _SA

            _span = _otel_trace.get_current_span()
            if _span and _span.is_recording():
                _span.set_attribute(_SA.RAG_QUERY_RETRIEVAL_STRATEGY, retrieval_intent)
                _span.set_attribute(_SA.RAG_QUERY_CONFIDENCE_SCORE, float(query_confidence))
                _span.set_attribute(_SA.RAG_QUERY_AMBIGUITY_SCORE, float(query_ambiguity))
                _span.set_attribute(_SA.RAG_QUERY_RETRIEVAL_INTENT, retrieval_intent)
                
                # Capture query type
                if query_type:
                    _span.set_attribute(_SA.RAG_QUERY_TYPE, query_type)
                
                # Capture full metadata as JSON
                if query_metadata:
                    _span.set_attribute(
                        _SA.RAG_QUERY_METADATA_FILTERS, 
                        _json.dumps(query_metadata)[:4000]
                    )
        except Exception:
            pass  # tracing must never break business logic
        
        try:
            # Create workflow context
            workflow_context = WorkflowContext(query=query)
            
            # Build execution plan
            plan = await self.planner.build_execution_plan(
                query=query,
                workflow_context=workflow_context,
                context=context,
            )
            
            # Execute the plan
            result = await self._execute_plan(plan, workflow_context, context)
            
            # Save state checkpoint
            await self.state_store.save_state(
                execution_id=context.execution_id,
                state={"workflow": workflow_context, "result": result},
            )
            
            if result.success:
                self.logger.info("query_execution_completed", query_id=query.id)
            else:
                self.logger.error("query_execution_failed", query_id=query.id, error=result.error)
            return result
            
        except Exception as e:
            self.logger.error("query_execution_failed", query_id=query.id, error=str(e))
            raise

    @trace_pipeline(name="ingestion_pipeline")
    async def execute_ingestion(
        self,
        documents: List[Any],
        context: Optional[ExecutionContext] = None,
    ) -> AgentResult:
        """
        Execute document ingestion pipeline.
        
        This processes documents through:
        1. Parsing
        2. Chunking
        3. Embedding
        4. Storage
        
        Args:
            documents: Documents to ingest
            context: Optional execution context
            
        Returns:
            AgentResult with ingestion results
        """
        context = context or ExecutionContext()
        self.logger.info("ingestion_started", num_documents=len(documents))
        
        try:
            # Create workflow context
            workflow_context = WorkflowContext()
            
            # Build ingestion plan
            plan = await self.planner.build_ingestion_plan(
                documents=documents,
                workflow_context=workflow_context,
                context=context,
            )
            
            # Execute the plan
            result = await self._execute_plan(plan, workflow_context, context)
            
            if result.success:
                self.logger.info("ingestion_completed", num_documents=len(documents))
            else:
                self.logger.error(
                    "ingestion_completed_with_error",
                    num_documents=len(documents),
                    error=result.error,
                )
            return result
            
        except Exception as e:
            self.logger.error("ingestion_failed", error=str(e))
            raise

    async def _execute_plan(
        self,
        plan: ExecutionPlan,
        workflow_context: WorkflowContext,
        context: ExecutionContext,
    ) -> AgentResult:
        """
        Execute an execution plan.
        
        Args:
            plan: Execution plan to execute
            workflow_context: Workflow context
            context: Execution context
            
        Returns:
            AgentResult with execution results
        """
        self.logger.info("plan_execution_started", plan_id=plan.plan_id)
        
        # TODO: Implement parallel execution for independent steps
        # TODO: Implement error handling and retry logic
        # TODO: Implement streaming support
        
        results: Dict[UUID, AgentResult] = {}
        
        while not plan.is_complete():
            # Get steps ready to execute
            ready_steps = plan.get_ready_steps()
            
            if not ready_steps:
                self.logger.warning("no_ready_steps", plan_id=plan.plan_id)
                break
            
            # Execute ready steps
            for step in ready_steps:
                agent = self.get_agent(step.agent_name)
                if not agent:
                    self.logger.error("agent_not_found", agent_name=step.agent_name)
                    step.status = ExecutionStatus.FAILED
                    continue
                
                # Prepare input
                step_input_data = self._build_step_input(step, results, workflow_context)
                agent_input = AgentInput(
                    data=step_input_data,
                    parameters=step.parameters,
                )
                
                # Execute agent
                try:
                    result = await agent.execute(agent_input, context)
                    results[step.step_id] = result
                    step.status = (
                        ExecutionStatus.COMPLETED if result.success else ExecutionStatus.FAILED
                    )

                    # Add to execution history
                    workflow_context.add_execution_step({
                        "step_id": str(step.step_id),
                        "agent_name": step.agent_name,
                        "success": result.success,
                    })

                    if (
                        step.agent_name == "ChunkingAgent"
                        and isinstance(result.data, list)
                        and result.data
                        and all(isinstance(chunk, Chunk) for chunk in result.data)
                    ):
                        context.add_metadata("corpus", InMemoryCorpusStore(result.data))

                    if not result.success:
                        self.logger.error(
                            "step_execution_returned_failure",
                            step_id=step.step_id,
                            agent_name=step.agent_name,
                            error=result.error,
                        )
                        return result
                    
                except Exception as e:
                    self.logger.error("step_execution_failed", step_id=step.step_id, error=str(e))
                    step.status = ExecutionStatus.FAILED
                    return AgentResult(success=False, data=None, error=str(e))
        
        # Return final result (last step's result)
        if results:
            final_result = list(results.values())[-1]
            return final_result
        
        return AgentResult(success=False, data=None, error="No steps executed")

    def _build_step_input(
        self,
        step: Any,
        results: Dict[UUID, AgentResult],
        workflow_context: WorkflowContext,
    ) -> Any:
        """
        Build runtime input for a step using dependency outputs.

        This allows downstream agents like reranking and generation to consume
        upstream retrieval results instead of only their static plan payload.
        """
        dependency_results = [
            results[dep_id].data
            for dep_id in step.dependencies
            if dep_id in results and results[dep_id].success
        ]

        base_input = dict(step.input_data)

        if not dependency_results:
            if step.agent_name == "RetrievalAgent":
                if workflow_context.query is not None:
                    return workflow_context.query
                query_text = base_input.get("query", "")
                return Query(id="", text=query_text)
            if step.agent_name == "ParsingAgent" and "documents" in base_input:
                return base_input["documents"]
            return base_input

        if step.agent_name in {"SparseIndexAgent", "EmbeddingAgent", "VectorStoreAgent"}:
            if dependency_results:
                return dependency_results[-1]

        if step.agent_name == "ReRankingAgent":
            return dependency_results[-1]

        if step.agent_name == "RetrievalAgent":
            base_query = workflow_context.query
            if base_query is None:
                query_text = str(base_input.get("query", ""))
                base_query = Query(id="", text=query_text)

            query_metadata = dict(getattr(base_query, "metadata", {}) or {})
            upstream_result = dependency_results[-1]

            if hasattr(upstream_result, "retrieval_intent"):
                query_metadata["retrieval_intent"] = str(
                    getattr(upstream_result, "retrieval_intent")
                )
            if hasattr(upstream_result, "ambiguity_score"):
                ambiguity_score = float(getattr(upstream_result, "ambiguity_score") or 0.0)
                query_metadata["ambiguity_score"] = ambiguity_score
                query_metadata["clarification_needed"] = ambiguity_score > 0.0
            if hasattr(upstream_result, "confidence_score"):
                query_metadata["confidence_score"] = float(
                    getattr(upstream_result, "confidence_score") or 0.0
                )
            if hasattr(upstream_result, "retriever_hints"):
                hints = getattr(upstream_result, "retriever_hints")
                query_metadata["need_diversity"] = bool(
                    getattr(hints, "use_mmr", False)
                )
                preferred_document_types = getattr(
                    hints, "preferred_document_types", []
                ) or []
                if preferred_document_types:
                    query_metadata["document_type"] = str(preferred_document_types[0])
            if "document_type" not in query_metadata and hasattr(
                upstream_result, "inferred_document_types"
            ):
                inferred_document_types = getattr(
                    upstream_result, "inferred_document_types", []
                ) or []
                if inferred_document_types:
                    query_metadata["document_type"] = str(inferred_document_types[0])

            return Query(
                id=base_query.id,
                text=base_query.text,
                parameters=dict(getattr(base_query, "parameters", {}) or {}),
                metadata=query_metadata,
                created_at=base_query.created_at,
            )

        if step.agent_name == "GenerationAgent":
            upstream_result = dependency_results[-1]
            if hasattr(upstream_result, "chunks"):
                base_input["context"] = upstream_result.chunks
            else:
                base_input["context"] = upstream_result

            if workflow_context.query and "query" not in base_input:
                base_input["query"] = workflow_context.query.text

            return base_input

        if not base_input and len(dependency_results) == 1:
            return dependency_results[0]

        base_input["upstream_results"] = [
            self._serialize_result_data(result_data) for result_data in dependency_results
        ]
        return base_input

    def _serialize_result_data(self, data: Any) -> Any:
        """Serialize dataclass-like result data for workflow handoff metadata."""
        if is_dataclass(data):
            return asdict(data)
        return data

    async def coordinate_agents(
        self,
        agent_names: List[str],
        input_data: Any,
        context: ExecutionContext,
    ) -> List[AgentResult]:
        """
        Coordinate execution of multiple agents.
        
        Args:
            agent_names: List of agent names to execute
            input_data: Input data for agents
            context: Execution context
            
        Returns:
            List of agent results
        """
        self.logger.info("coordinating_agents", num_agents=len(agent_names))
        
        results = []
        for agent_name in agent_names:
            agent = self.get_agent(agent_name)
            if not agent:
                self.logger.warning("agent_not_found", agent_name=agent_name)
                continue
            
            agent_input = AgentInput(data=input_data)
            result = await agent.execute(agent_input, context)
            results.append(result)
        
        return results

    async def manage_workflow(
        self,
        workflow_id: UUID,
        action: str,
    ) -> Dict[str, Any]:
        """
        Manage workflow lifecycle.
        
        Args:
            workflow_id: Workflow identifier
            action: Action to perform (pause, resume, cancel)
            
        Returns:
            Workflow status
        """
        self.logger.info("managing_workflow", workflow_id=workflow_id, action=action)
        
        # TODO: Implement workflow management
        # - Pause execution
        # - Resume execution
        # - Cancel execution
        # - Get status
        
        return {"workflow_id": str(workflow_id), "action": action, "status": "pending"}

    def __repr__(self) -> str:
        """String representation."""
        return f"GlobalOrchestrator(agents={len(self._agents)})"
