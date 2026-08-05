"""Global orchestrator for coordinating agent execution."""

from dataclasses import asdict, is_dataclass
import json
import structlog
import time
from typing import Any, Dict, List, Optional
from uuid import UUID

from packages.core.agents.base import BaseAgent
from packages.core.context import ExecutionContext
from packages.core.metrics import MetricsCollector
from packages.core.step_details import (
    capture_enabled as capture_step_details_enabled,
    chunks_section,
    code_section,
    collected_step_details,
    has_step_detail,
    kv_section,
    record_step_detail,
    set_current_step,
    table_section,
    text_section,
)
from packages.core.step_events import emit_step_event as _emit_step_event
from packages.deep_research.config import DeepResearchRuntimeConfig
from packages.observability.attributes import SpanAttributes
from packages.observability.decorators import trace_pipeline
from packages.orchestration.decision_engine import DecisionEngine
from packages.orchestration.evidence_digest import build_evidence_digest
from packages.orchestration.execution_plan import ExecutionPlan
from packages.orchestration.planner import PlannerAgent
from packages.orchestration.runtime_state import RuntimeStateStore
from packages.orchestration.workflow_context import WorkflowContext
from packages.orchestration.trace_manager import TraceManager
from packages.shared.config import get_settings
from packages.shared.types import (
    AgentInput,
    AgentResult,
    Chunk,
    ExecutionStatus,
    GenerationResult,
    Query,
    RetrievalResult,
)

logger = structlog.get_logger(__name__)

# Shown under the "Deep research engaged" step so the user knows why it fired.
_DEEP_TRIGGER_LABELS = {
    "missing_information": "The sources did not cover the question — digging deeper.",
    "low_confidence": "The first answer was low confidence — digging deeper.",
    "no_sources_cited": "No sources backed the first answer — digging deeper.",
    "forced_by_user": "Deep research was requested for this query.",
    "deep_only_requested": (
        "Deep research ran directly — the single-pass answer was skipped."
    ),
    "plan_requires_multi_step": (
        "The query planner judged this question to need more than one lookup."
    ),
}

# Ceiling on the table catalog handed to the planner. A large report holds a few
# dozen tables; listing them costs one short line each, and beyond this the prompt
# is better spent on the passages themselves.
_MAX_CATALOG_TABLES = 30


def _set_current_span_json(key: str, value: Any) -> None:
    try:
        from opentelemetry import trace as _otel_trace

        span = _otel_trace.get_current_span()
        if span and span.is_recording():
            span.set_attribute(key, json.dumps(value, default=str)[:4000])
    except Exception:
        pass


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
        query_corpus_id = query_metadata.get("corpus_id")
        query_document_id = query_metadata.get("document_id")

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
                if query_corpus_id:
                    _span.set_attribute(_SA.RAG_QUERY_CORPUS_ID, str(query_corpus_id))
                if query_document_id:
                    _span.set_attribute(_SA.RAG_QUERY_DOCUMENT_ID, str(query_document_id))

                # Capture full metadata as JSON
                if query_metadata:
                    _span.set_attribute(
                        _SA.RAG_QUERY_METADATA_FILTERS, _json.dumps(query_metadata)[:4000]
                    )
        except Exception:
            pass  # tracing must never break business logic

        try:
            # Create workflow context
            workflow_context = WorkflowContext(query=query)

            result: Optional[AgentResult] = None
            deep_attempted = False

            # "deep only": answer with multi-hop research and skip the single
            # pass entirely. Yields None to ask for the normal pipeline when
            # deep research is unavailable or fails, so an answer still comes back.
            if self._deep_research_mode(query) == "only":
                result, deep_attempted = await self._try_deep_research_only(
                    workflow_context, context
                )

            if result is None:
                # Build execution plan
                plan = await self.planner.build_execution_plan(
                    query=query,
                    workflow_context=workflow_context,
                    context=context,
                )

                # Execute the plan
                result = await self._execute_plan(plan, workflow_context, context)

                # Escalate to multi-hop research when the single pass fell short.
                # Skipped when deep research already ran and failed above — it
                # would only burn another full multi-hop budget to fail again.
                if not deep_attempted:
                    result = await self._maybe_deep_research(
                        result, workflow_context, context
                    )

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

    @staticmethod
    def _should_escalate(result: AgentResult) -> Optional[str]:
        """Decide whether normal RAG failed badly enough to warrant deep research.

        Reads the signals ``StructuredGeneration`` and the grounding heuristics
        already emit — no prompt or generation change is involved.

        Args:
            result: Result of the normal execution plan.

        Returns:
            A short trigger reason, or ``None`` to keep the normal answer.
        """
        if not result.success or result.data is None:
            return None

        meta = dict(getattr(result.data, "metadata", {}) or {})

        # An empty index cannot be fixed by retrieving harder.
        if str(meta.get("reason") or "") == "empty_retrieval_store":
            return None

        if bool(meta.get("missing_information")):
            return "missing_information"
        if str(meta.get("confidence") or "").lower() == "low":
            return "low_confidence"
        if not getattr(result.data, "citations", None):
            return "no_sources_cited"
        return None

    async def _maybe_deep_research(
        self,
        result: AgentResult,
        workflow_context: WorkflowContext,
        context: Optional[ExecutionContext],
    ) -> AgentResult:
        """Run the deep research agent when the normal pass could not answer.

        Deep research is best-effort: if it is disabled, unregistered, or raises,
        the original result is returned untouched so the user still gets the
        normal answer.

        Args:
            result: Result of the normal execution plan.
            workflow_context: Carries the query and the chunks already retrieved.
            context: Execution context, carrying the stores and step listener.

        Returns:
            The deep result when escalation ran successfully, else ``result``.
        """
        query = workflow_context.query
        if query is None:
            return result

        if not self._deep_research_enabled(query):
            return result

        # "always"/"only" run deep research even when the normal answer looked
        # fine. Neither can override ``enabled``, so the kill switch still wins.
        if self._deep_research_mode(query) in ("always", "only"):
            trigger_reason = "forced_by_user"
        else:
            trigger_reason = self._should_escalate(result)
            # A grounded plan that asked for more than one hop is a reason to run the
            # loop in its own right. Escalating only on a bad-looking answer means
            # the planner can see the question needs two lookups, say so, and be
            # ignored — which is the gap this whole path exists to close.
            if trigger_reason is None and self._plan_wants_the_loop(workflow_context):
                trigger_reason = "plan_requires_multi_step"
            if trigger_reason is None:
                return result

        if self.get_agent("DeepResearchAgent") is None:
            self.logger.warning("deep_research_agent_not_registered", query_id=query.id)
            return result

        deep = await self._invoke_deep_research(
            result,
            workflow_context,
            context,
            trigger_reason=trigger_reason,
        )
        return result if deep is None else deep

    @staticmethod
    def _fetch_table_catalog(
        workflow_context: WorkflowContext,
        context: Optional[ExecutionContext],
    ) -> List[Any]:
        """List the queryable tables in the documents this query is scoped to.

        Discovery by retrieval fails for exactly the tables that matter. A schema
        description is a dozen short lines; the prose around it repeats the same
        vocabulary for pages, so BM25 ranks the table far below the text that merely
        talks about it — measured at rank 87 for a question only that table could
        answer. Enumerating them makes the planner's choice a decision rather than a
        lottery.

        Best-effort throughout: no store, no index, or a failed query all yield an
        empty catalog, and the planner falls back to whatever retrieval surfaced.
        """
        # Imported here, not at module scope: `packages.table_query` reaches back
        # into retrieval, and a top-level edge from the orchestrator closes a cycle.
        from packages.table_query.catalog import SCHEMA_CONTENT_TYPE

        store = (getattr(context, "metadata", {}) or {}).get("sparse_store")
        fetch = getattr(store, "fetch_by_content_type", None)
        if fetch is None:
            return []

        query = workflow_context.query
        metadata = dict(getattr(query, "metadata", {}) or {})
        document_ids = metadata.get("document_ids") or (
            [metadata["document_id"]] if metadata.get("document_id") else None
        )

        try:
            return fetch(
                SCHEMA_CONTENT_TYPE,
                document_ids=[str(d) for d in document_ids] if document_ids else None,
                corpus_id=metadata.get("corpus_id"),
                limit=_MAX_CATALOG_TABLES,
            )
        except Exception as exc:  # noqa: BLE001 - enrichment, never fatal
            logger.warning("table_catalog_fetch_failed", error=str(exc)[:200])
            return []

    @staticmethod
    def _apply_presentation_intent(
        step: Any,
        base_input: Dict[str, Any],
        workflow_context: WorkflowContext,
    ) -> None:
        """Switch generation to the presentation strategy when the plan asked for it.

        Silently does nothing unless the feature is enabled, the planner marked the
        answer eligible, and it chose a layout other than prose — so the default
        remains the strategy the policy engine picked.
        """
        if not get_settings().planning.presentation_enabled:
            return

        plan = workflow_context.get_metadata("retrieval_plan")
        presentation = getattr(plan, "presentation", None)
        if presentation is None or not presentation.eligible:
            return

        step.parameters = {
            **dict(step.parameters or {}),
            "strategy": "presentation",
            "layout": presentation.layout.value,
        }
        base_input["presentation_layout"] = presentation.layout.value

    @staticmethod
    def _plan_wants_the_loop(workflow_context: WorkflowContext) -> bool:
        """Whether the grounded plan asked for work a single pass cannot do."""
        plan = workflow_context.get_metadata("retrieval_plan")
        if plan is None:
            return False
        approach = getattr(getattr(plan, "approach", None), "value", None)
        return approach in {"multi_step", "table_first", "deep"}

    @staticmethod
    def _deep_research_overrides(query: Any) -> Dict[str, Any]:
        """Return the request's ``parameters.deep_research`` block, or empty."""
        params = dict(getattr(query, "parameters", {}) or {})
        overrides = params.get("deep_research")
        return overrides if isinstance(overrides, dict) else {}

    @classmethod
    def _deep_research_enabled(cls, query: Any) -> bool:
        """Whether deep research may run at all for this query."""
        overrides = cls._deep_research_overrides(query)
        return bool(overrides.get("enabled", get_settings().deep_research.enabled))

    @classmethod
    def _deep_research_mode(cls, query: Any) -> str:
        """Resolve the requested deep research mode.

        Returns one of ``"auto"`` (escalate only when the single pass falls
        short), ``"always"`` (single pass, then deep research), or ``"only"``
        (skip the single pass and answer with deep research).

        ``force: true`` is the older spelling of ``"always"`` and is still
        honoured so existing callers keep working.
        """
        overrides = cls._deep_research_overrides(query)
        mode = str(overrides.get("mode") or "").strip().lower()
        if mode in ("always", "only", "auto"):
            return mode
        return "always" if bool(overrides.get("force")) else "auto"

    async def _try_deep_research_only(
        self,
        workflow_context: WorkflowContext,
        context: Optional[ExecutionContext],
    ) -> tuple[Optional[AgentResult], bool]:
        """Answer with deep research directly, skipping the single pass.

        Runs retrieval (and reranking) only, purely to seed the deep agent's
        evidence pool, then hands off. The expensive query transform and
        generation steps are never planned — the deep agent does its own
        decomposition and synthesis.

        Args:
            workflow_context: Carries the query; receives the seed chunks.
            context: Execution context, carrying the stores and step listener.

        Returns:
            ``(result, attempted)``. ``result`` is ``None`` to mean "fall back to
            the normal pipeline", used when deep research is unavailable or
            fails, so the user still gets an answer. ``attempted`` says whether
            the agent actually ran, so the fallback does not invoke a deep agent
            that just failed a second time.
        """
        query = workflow_context.query
        if query is None:
            return None, False

        if not self._deep_research_enabled(query):
            self.logger.info("deep_research_only_disabled", query_id=query.id)
            return None, False

        if self.get_agent("DeepResearchAgent") is None:
            self.logger.warning("deep_research_agent_not_registered", query_id=query.id)
            return None, False

        seed_plan = await self.planner.build_seed_retrieval_plan(
            query=query,
            workflow_context=workflow_context,
            context=context,
        )
        seed_result = await self._execute_plan(seed_plan, workflow_context, context)

        # The normal path sets this while building the GenerationAgent step, which
        # this plan does not have — so seed the evidence pool explicitly or the
        # deep agent starts cold.
        seed_chunks = getattr(getattr(seed_result, "data", None), "chunks", None)
        if isinstance(seed_chunks, list):
            workflow_context.set_metadata("context_chunks", seed_chunks)

        deep = await self._invoke_deep_research(
            seed_result,
            workflow_context,
            context,
            trigger_reason="deep_only_requested",
        )
        return deep, True

    async def _invoke_deep_research(
        self,
        result: AgentResult,
        workflow_context: WorkflowContext,
        context: Optional[ExecutionContext],
        *,
        trigger_reason: str,
    ) -> Optional[AgentResult]:
        """Run the deep research agent and merge its result over ``result``.

        Args:
            result: Result whose debug payload the deep report is layered onto.
            workflow_context: Carries the query and the chunks already retrieved.
            context: Execution context, carrying the stores and step listener.
            trigger_reason: Why deep research fired; shown in the UI.

        Returns:
            The merged deep result, or ``None`` when deep research failed.
        """
        query = workflow_context.query
        agent = self.get_agent("DeepResearchAgent")
        if query is None or agent is None:
            return None

        params = dict(getattr(query, "parameters", {}) or {})
        overrides = self._deep_research_overrides(query)
        settings = get_settings().deep_research

        base_config = DeepResearchRuntimeConfig(
            max_depth=settings.max_depth,
            max_total_hops=settings.max_total_hops,
            breadth=settings.breadth,
            time_budget_s=settings.time_budget_s,
            sub_question_top_k=settings.sub_question_top_k,
            max_evidence_chunks=settings.max_evidence_chunks,
            stagnation_hops=settings.stagnation_hops,
        )
        # Passed per-request rather than assigned onto the agent: the
        # orchestrator holds one shared agent instance, so mutating it here
        # would let concurrent queries clobber each other's budgets.
        run_config = base_config.merged_with(overrides)

        self.logger.info(
            "deep_research_escalation_triggered",
            query_id=query.id,
            trigger_reason=trigger_reason,
            max_depth=run_config.max_depth,
            max_total_hops=run_config.max_total_hops,
        )

        await _emit_step_event(
            context,
            {
                "type": "step_start",
                "agent_name": "DeepResearchAgent",
                "step_id": "deep-engaged",
                "label": "Deep research engaged",
                "detail": _DEEP_TRIGGER_LABELS.get(
                    trigger_reason, "The first answer was incomplete."
                ),
            },
        )
        started = time.perf_counter()

        query_meta = dict(getattr(query, "metadata", {}) or {})
        payload = {
            "query": query,
            "seed_chunks": workflow_context.get_metadata("context_chunks") or [],
            "trigger_reason": trigger_reason,
            "response_style": params.get("response_style") or query_meta.get("response_style"),
            "retrieval_strategy": query_meta.get("retrieval_strategy") or "hybrid",
            "config": run_config,
            # When present, the loop executes these steps instead of guessing its
            # own first hop — including any table query the planner chose.
            "seed_plan": workflow_context.get_metadata("retrieval_plan"),
            # Schema chunks for every table in scope, so a planned table query can
            # reach a table retrieval never ranked highly enough to return.
            "table_catalog": workflow_context.get_metadata("table_catalog") or [],
        }

        try:
            deep_result = await agent.execute(AgentInput(data=payload), context)
        except Exception as exc:
            self.logger.error("deep_research_failed", query_id=query.id, error=str(exc))
            deep_result = AgentResult(success=False, data=None, error=str(exc))

        duration_ms = int((time.perf_counter() - started) * 1000)
        await _emit_step_event(
            context,
            {
                "type": "step_complete",
                "agent_name": "DeepResearchAgent",
                "step_id": "deep-engaged",
                "label": "Deep research engaged",
                "detail": "Multi-hop research complete.",
                "success": bool(deep_result.success),
                "duration_ms": duration_ms,
                **({"error": deep_result.error} if not deep_result.success else {}),
            },
        )

        if not deep_result.success or deep_result.data is None:
            return None

        # Preserve the debug/evaluation payloads the normal pass assembled and
        # layer the deep report on top, so the UI keeps its retrieval detail.
        execution_debug = dict((result.metadata or {}).get("execution_debug") or {})
        execution_debug["deep_research"] = dict(
            (deep_result.metadata or {}).get("deep_research") or {}
        )

        merged_metadata = {
            **dict(result.metadata or {}),
            **dict(deep_result.metadata or {}),
            "execution_debug": execution_debug,
        }
        workflow_context.add_execution_step(
            {
                "step_id": "deep-research",
                "agent_name": "DeepResearchAgent",
                "success": True,
                "duration_ms": duration_ms,
            }
        )
        execution_debug["execution_history"] = list(workflow_context.execution_history)
        # Refreshed rather than inherited: the hops and the synthesis recorded
        # their own detail after the single-pass debug payload was assembled.
        execution_debug["step_details"] = collected_step_details(context)

        return AgentResult(
            success=True,
            data=deep_result.data,
            metadata=merged_metadata,
            execution_time_ms=duration_ms,
        )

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
        corpus_ids = sorted(
            {
                str(doc.metadata.get("corpus_id"))
                for doc in documents
                if isinstance(getattr(doc, "metadata", None), dict)
                and doc.metadata.get("corpus_id")
            }
        )
        document_ids = [
            str(getattr(doc, "id", "")) for doc in documents if getattr(doc, "id", None)
        ]
        try:
            from opentelemetry import trace as _otel_trace
            from packages.observability.attributes import SpanAttributes as _SA

            _span = _otel_trace.get_current_span()
            if _span and _span.is_recording():
                if corpus_ids:
                    _span.set_attribute(_SA.INGESTION_CORPUS_ID, corpus_ids[0])
                if document_ids:
                    _span.set_attribute(_SA.INGESTION_DOCUMENT_IDS, str(document_ids[:50]))
        except Exception:
            pass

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
        evaluation_payload: Dict[str, Any] = {}
        step_index = 0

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
                step_input_data = self._build_step_input(
                    step, results, workflow_context, context
                )
                agent_input = AgentInput(
                    data=step_input_data,
                    parameters=step.parameters,
                    metadata={
                        "plan_id": str(plan.plan_id),
                        "step_id": str(step.step_id),
                        "step_agent": step.agent_name,
                        "dependencies": [str(dep_id) for dep_id in step.dependencies],
                    },
                )

                _set_current_span_json(
                    SpanAttributes.INGESTION_PLAN_STEPS,
                    [
                        {
                            "step_id": str(s.step_id),
                            "agent_name": s.agent_name,
                            "dependencies": [str(dep_id) for dep_id in s.dependencies],
                            "status": getattr(s.status, "value", str(s.status)),
                            "parameters": dict(s.parameters or {}),
                        }
                        for s in plan.steps
                    ],
                )

                # Two RetrievalAgent steps can appear in one plan — the probe that
                # informs planning and the pass that gathers the answer's evidence.
                # They would otherwise render as two identically named rows.
                is_probe = bool((step.input_data or {}).get("probe"))

                # Execute agent
                try:
                    await _emit_step_event(
                        context,
                        {
                            "type": "step_start",
                            "agent_name": step.agent_name,
                            "step_id": str(step.step_id),
                            "index": step_index,
                            **(
                                {
                                    "label": "Corpus probe",
                                    "detail": "Sampling the corpus so the query planner can see what it holds.",
                                }
                                if is_probe
                                else {}
                            ),
                        },
                    )
                    step_started = time.perf_counter()
                    # Named so that code deeper in the stack — a generation
                    # strategy holding the prompt, say — can record detail
                    # against this row without knowing the plan step id.
                    set_current_step(context, str(step.step_id))
                    result = await agent.execute(agent_input, context)
                    duration_ms = int((time.perf_counter() - step_started) * 1000)
                    self._capture_evaluation_payload(
                        evaluation_payload=evaluation_payload,
                        agent_name=step.agent_name,
                        step_input_data=step_input_data,
                        result=result,
                        context=context,
                    )
                    self._capture_step_detail(
                        step_id=str(step.step_id),
                        agent_name=step.agent_name,
                        step_input_data=step_input_data,
                        result=result,
                        duration_ms=duration_ms,
                        context=context,
                        is_probe=is_probe,
                    )
                    set_current_step(context, None)
                    results[step.step_id] = result
                    step.status = (
                        ExecutionStatus.COMPLETED if result.success else ExecutionStatus.FAILED
                    )

                    # Add to execution history
                    workflow_context.add_execution_step(
                        {
                            "step_id": str(step.step_id),
                            "agent_name": step.agent_name,
                            "success": result.success,
                            "duration_ms": duration_ms,
                        }
                    )

                    await _emit_step_event(
                        context,
                        {
                            "type": "step_complete",
                            "agent_name": step.agent_name,
                            "step_id": str(step.step_id),
                            "index": step_index,
                            "success": result.success,
                            "duration_ms": duration_ms,
                        },
                    )
                    step_index += 1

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
                    # A crashed step is the one the user most wants to open, so it
                    # gets a detail entry too — the success path cannot record it.
                    record_step_detail(
                        context,
                        step_id=str(step.step_id),
                        agent_name=step.agent_name,
                        sections=[
                            kv_section("Step", {"Agent": step.agent_name, "Status": "failed"}),
                            text_section("Error", str(e)),
                        ],
                    )
                    set_current_step(context, None)
                    await _emit_step_event(
                        context,
                        {
                            "type": "step_complete",
                            "agent_name": step.agent_name,
                            "step_id": str(step.step_id),
                            "index": step_index,
                            "success": False,
                            "error": str(e),
                        },
                    )
                    step_index += 1
                    return AgentResult(success=False, data=None, error=str(e))

        # Return final result (last step's result)
        if results:
            final_result = list(results.values())[-1]
            if final_result.success:
                query_meta = dict(getattr(workflow_context.query, "metadata", {}) or {})
                execution_debug = {
                    "query_transform_skipped": bool(
                        plan.metadata.get("query_transform_skipped", False)
                    ),
                    "query_transform_skip_reason": plan.metadata.get("query_transform_skip_reason"),
                    "original_query": (
                        query_meta.get("original_query_text")
                        or (
                            workflow_context.query.text
                            if workflow_context.query is not None
                            else None
                        )
                    ),
                    "transformed_query": (
                        evaluation_payload.get("transformed_query")
                        or evaluation_payload.get("query")
                    ),
                    "retrieval_intent": evaluation_payload.get("retrieval_intent")
                    or query_meta.get("retrieval_intent"),
                    "retrieval_strategy": evaluation_payload.get("retrieval_strategy")
                    or query_meta.get("retrieval_strategy"),
                    "query_type": evaluation_payload.get("query_type")
                    or query_meta.get("query_type"),
                    "rewritten_queries": evaluation_payload.get("rewritten_queries"),
                    "applied_tools": evaluation_payload.get("applied_tools"),
                    "transformation_trace": evaluation_payload.get("transformation_trace"),
                    "keyword_queries": evaluation_payload.get("keyword_queries"),
                    "semantic_queries": evaluation_payload.get("semantic_queries"),
                    "decomposed_queries": evaluation_payload.get("decomposed_queries"),
                    "hyde_used": evaluation_payload.get("hyde_used"),
                    "retrieved_chunks": evaluation_payload.get("retrieved_chunks"),
                    "reranked_chunks": evaluation_payload.get("reranked_chunks"),
                    "retrieval_scores": evaluation_payload.get("retrieval_scores"),
                    "rerank_scores": evaluation_payload.get("rerank_scores"),
                    "retrieval_backend": evaluation_payload.get("retrieval_backend"),
                    "generation_model": evaluation_payload.get("generation_model"),
                    "generation_strategy": evaluation_payload.get("generation_strategy"),
                    "generation_provider": evaluation_payload.get("generation_provider"),
                    "execution_history": list(workflow_context.execution_history),
                    "step_details": collected_step_details(context),
                }
                final_result.metadata = {
                    **dict(final_result.metadata or {}),
                    "evaluation_payload": evaluation_payload,
                    "execution_debug": execution_debug,
                }
            return final_result

        return AgentResult(success=False, data=None, error="No steps executed")

    def _build_step_input(
        self,
        step: Any,
        results: Dict[UUID, AgentResult],
        workflow_context: WorkflowContext,
        context: Optional[ExecutionContext] = None,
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

        if step.agent_name == "QueryTransformAgent":
            # A transform step only has a dependency when a probe pass ran, so its
            # upstream result is that probe's chunks. Summarising them here — rather
            # than inside the agent — keeps the agent free of retrieval types and
            # fills `retrieval_context`, the input field the transform prompts have
            # always rendered but nothing ever populated.
            upstream_result = dependency_results[-1]
            probe_chunks = getattr(upstream_result, "chunks", None)
            if isinstance(probe_chunks, list) and probe_chunks:
                catalog = self._fetch_table_catalog(workflow_context, context)
                digest = build_evidence_digest(probe_chunks, catalog_chunks=catalog)
                if not digest.is_empty:
                    base_input["retrieval_context"] = digest.to_dict()
                    workflow_context.set_metadata("evidence_digest", digest)
                # Kept for the evidence loop. A table the planner chose from the
                # catalog is by definition one retrieval did not surface, so the
                # loop must carry its schema chunk or the table agent cannot find
                # the very table the plan names.
                if catalog:
                    workflow_context.set_metadata("table_catalog", catalog)
            return base_input

        if step.agent_name == "RetrievalAgent":
            base_query = workflow_context.query
            if base_query is None:
                query_text = str(base_input.get("query", ""))
                base_query = Query(id="", text=query_text)

            query_metadata = dict(getattr(base_query, "metadata", {}) or {})
            query_parameters = dict(getattr(base_query, "parameters", {}) or {})
            upstream_result = dependency_results[-1]
            transformed_query_text = base_query.text

            normalized_query = getattr(upstream_result, "normalized_query", None)
            if isinstance(normalized_query, str) and normalized_query.strip():
                transformed_query_text = normalized_query.strip()
                query_metadata["normalized_query"] = transformed_query_text

            rewritten_queries = getattr(upstream_result, "rewritten_queries", None)
            if isinstance(rewritten_queries, list) and rewritten_queries:
                query_metadata["rewritten_queries"] = [str(query) for query in rewritten_queries]

            keyword_queries = getattr(upstream_result, "keyword_queries", None)
            if isinstance(keyword_queries, list) and keyword_queries:
                query_metadata["keyword_queries"] = [str(query) for query in keyword_queries]

            semantic_queries = getattr(upstream_result, "semantic_queries", None)
            if isinstance(semantic_queries, list) and semantic_queries:
                query_metadata["semantic_queries"] = [str(query) for query in semantic_queries]

            metadata_filters = getattr(upstream_result, "metadata_filters", None)
            if isinstance(metadata_filters, dict) and metadata_filters:
                query_metadata["metadata_filters"] = dict(metadata_filters)

            hypothetical_document = getattr(upstream_result, "hypothetical_document", None)
            if isinstance(hypothetical_document, str) and hypothetical_document.strip():
                query_metadata["hypothetical_document"] = hypothetical_document

            if transformed_query_text != base_query.text:
                query_metadata["original_query_text"] = base_query.text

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
                query_metadata["need_diversity"] = bool(getattr(hints, "use_mmr", False))
                query_parameters["top_k"] = int(
                    getattr(hints, "top_k", query_parameters.get("top_k", 10)) or 10
                )
                preferred_document_types = getattr(hints, "preferred_document_types", []) or []
                if preferred_document_types:
                    query_metadata["document_type"] = str(preferred_document_types[0])
            if "document_type" not in query_metadata and hasattr(
                upstream_result, "inferred_document_types"
            ):
                inferred_document_types = (
                    getattr(upstream_result, "inferred_document_types", []) or []
                )
                if inferred_document_types:
                    query_metadata["document_type"] = str(inferred_document_types[0])

            if hasattr(upstream_result, "retrieval_strategy"):
                query_metadata["retrieval_strategy"] = str(
                    getattr(upstream_result, "retrieval_strategy")
                )

            # Kept for the evidence loop, which runs after this plan finishes. The
            # answering pass below still happens either way — its chunks become the
            # loop's seed evidence rather than being re-retrieved.
            retrieval_plan = getattr(upstream_result, "retrieval_plan", None)
            if retrieval_plan is not None:
                workflow_context.set_metadata("retrieval_plan", retrieval_plan)

            return Query(
                id=base_query.id,
                text=transformed_query_text,
                parameters=query_parameters,
                metadata=query_metadata,
                created_at=base_query.created_at,
            )

        if step.agent_name == "TableQueryAgent":
            upstream_result = dependency_results[-1]
            base_input["context"] = (
                upstream_result.chunks
                if hasattr(upstream_result, "chunks")
                else upstream_result
            )
            if workflow_context.query and not base_input.get("query"):
                base_input["query"] = workflow_context.query.text
            return base_input

        if step.agent_name == "GenerationAgent":
            upstream_result = dependency_results[-1]
            if hasattr(upstream_result, "chunks"):
                base_input["context"] = upstream_result.chunks
            else:
                base_input["context"] = upstream_result

            # Kept so a deep research escalation can seed its evidence pool with
            # the passages this pass already found instead of re-retrieving them.
            if isinstance(base_input["context"], list):
                workflow_context.set_metadata("context_chunks", base_input["context"])

            if workflow_context.query and "query" not in base_input:
                base_input["query"] = workflow_context.query.text
                conversation_history = (getattr(workflow_context.query, "metadata", {}) or {}).get(
                    "conversation_history"
                )
                if conversation_history and "conversation_history" not in base_input:
                    base_input["conversation_history"] = conversation_history

            # The plan is built before the query transform runs, so the presentation
            # decision cannot be made when this step is created — only now, once the
            # planner's intent is known. Written onto the step's parameters because
            # that is where GenerationAgent reads its strategy from.
            self._apply_presentation_intent(step, base_input, workflow_context)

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

    @staticmethod
    def _compact_transformation_trace(raw_trace: Any, limit: int = 10) -> List[Dict[str, Any]]:
        if not isinstance(raw_trace, list):
            return []
        compact: List[Dict[str, Any]] = []
        for item in raw_trace[:limit]:
            if not isinstance(item, dict):
                continue
            compact.append(
                {
                    "tool": str(item.get("tool") or item.get("tool_name") or ""),
                    "description": str(item.get("description") or ""),
                }
            )
        return compact

    @staticmethod
    def _format_retrieval_backend(context: Optional[ExecutionContext]) -> Optional[str]:
        if context is None:
            return None
        metadata = dict(getattr(context, "metadata", {}) or {})
        dense = metadata.get("vector_store_backend")
        sparse = metadata.get("sparse_store_backend")
        parts = []
        if dense:
            parts.append(str(dense))
        if sparse:
            parts.append(str(sparse))
        if not parts:
            return None
        return " + ".join(parts)

    def _capture_evaluation_payload(
        self,
        *,
        evaluation_payload: Dict[str, Any],
        agent_name: str,
        step_input_data: Any,
        result: AgentResult,
        context: Optional[ExecutionContext] = None,
    ) -> None:
        """Preserve the live query payload needed for async evaluation."""
        if not result.success:
            return

        if agent_name == "QueryTransformAgent":
            output = result.data
            rewritten_queries = getattr(output, "rewritten_queries", None)
            if isinstance(rewritten_queries, list) and rewritten_queries:
                evaluation_payload["rewritten_queries"] = [str(item) for item in rewritten_queries]
            retrieval_intent = getattr(output, "retrieval_intent", None)
            if retrieval_intent is not None:
                evaluation_payload["retrieval_intent"] = (
                    retrieval_intent.value
                    if hasattr(retrieval_intent, "value")
                    else str(retrieval_intent)
                )
            retrieval_strategy = getattr(output, "retrieval_strategy", None)
            if retrieval_strategy is not None:
                evaluation_payload["retrieval_strategy"] = (
                    retrieval_strategy.value
                    if hasattr(retrieval_strategy, "value")
                    else str(retrieval_strategy)
                )
            expected_answer_type = getattr(output, "expected_answer_type", None)
            if expected_answer_type is not None:
                evaluation_payload["query_type"] = (
                    expected_answer_type.value
                    if hasattr(expected_answer_type, "value")
                    else str(expected_answer_type)
                )
            applied_tools = getattr(output, "applied_tools", None)
            if isinstance(applied_tools, list) and applied_tools:
                evaluation_payload["applied_tools"] = [str(item) for item in applied_tools]
            trace = getattr(output, "transformation_trace", None)
            compact_trace = self._compact_transformation_trace(trace)
            if compact_trace:
                evaluation_payload["transformation_trace"] = compact_trace
            for field in ("keyword_queries", "semantic_queries", "decomposed_queries"):
                values = getattr(output, field, None)
                if isinstance(values, list) and values:
                    evaluation_payload[field] = [str(item) for item in values[:10]]
            hypothetical_document = getattr(output, "hypothetical_document", None)
            if isinstance(hypothetical_document, str) and hypothetical_document.strip():
                evaluation_payload["hyde_used"] = True
            normalized_query = getattr(output, "normalized_query", None)
            if isinstance(normalized_query, str) and normalized_query.strip():
                evaluation_payload["transformed_query"] = normalized_query.strip()
            return

        if agent_name == "RetrievalAgent" and isinstance(result.data, RetrievalResult):
            evaluation_payload["query"] = str(
                getattr(step_input_data, "text", "") or evaluation_payload.get("query") or ""
            )
            evaluation_payload["retrieved_chunks"] = self._serialize_chunks_for_evaluation(
                result.data.chunks
            )
            evaluation_payload["retrieval_scores"] = [
                float(score) for score in list(result.data.scores or [])[:20]
            ]
            metadata = dict(result.data.metadata or {})
            if metadata.get("corpus_id"):
                evaluation_payload["corpus_id"] = str(metadata["corpus_id"])
            if metadata.get("document_ids"):
                evaluation_payload["document_ids"] = [
                    str(item) for item in metadata["document_ids"][:50]
                ]
            retrieval_backend = self._format_retrieval_backend(context)
            if retrieval_backend:
                strategy = evaluation_payload.get("retrieval_strategy") or "hybrid"
                evaluation_payload["retrieval_backend"] = f"{strategy} ({retrieval_backend})"
            return

        if agent_name == "ReRankingAgent" and isinstance(result.data, RetrievalResult):
            evaluation_payload["reranked_chunks"] = self._serialize_chunks_for_evaluation(
                result.data.chunks
            )
            evaluation_payload["rerank_scores"] = [
                float(score) for score in list(result.data.scores or [])[:20]
            ]
            return

        if agent_name == "GenerationAgent" and isinstance(result.data, GenerationResult):
            context_chunks = []
            if isinstance(step_input_data, dict):
                context_chunks = list(step_input_data.get("context") or [])
                if step_input_data.get("query"):
                    evaluation_payload["query"] = str(step_input_data["query"])

            evaluation_payload["response"] = result.data.text
            evaluation_payload["citations"] = list(
                (result.data.metadata or {}).get("source_chunk_ids") or result.data.citations or []
            )
            if context_chunks:
                serialized_context = self._serialize_chunks_for_evaluation(context_chunks)
                evaluation_payload.setdefault("reranked_chunks", serialized_context)
                evaluation_payload["context_used"] = self._build_evaluation_context(context_chunks)
            generation_meta = dict(result.data.metadata or {})
            if generation_meta.get("model"):
                evaluation_payload["generation_model"] = str(generation_meta["model"])
            if generation_meta.get("strategy"):
                evaluation_payload["generation_strategy"] = str(generation_meta["strategy"])
            evaluation_payload["generation_provider"] = "ollama"

    def _capture_step_detail(
        self,
        *,
        step_id: str,
        agent_name: str,
        step_input_data: Any,
        result: AgentResult,
        duration_ms: int,
        context: Optional[ExecutionContext] = None,
        is_probe: bool = False,
    ) -> None:
        """Record what a plan step actually did, for the Execution Inspector.

        Unlike :meth:`_capture_evaluation_payload` this runs on failures too — a
        step that failed is the one a user most wants to open. Agents that hold
        detail only they can see (the generation prompt, the table SQL) record it
        themselves against the same ``step_id``; the two sets are merged.
        """
        if not capture_step_details_enabled(context):
            return

        # Agent, status and duration are already in the dialog header, so this
        # only carries what the header cannot show.
        sections: List[Any] = []
        if not result.success and result.error:
            sections.append(text_section("Error", result.error))

        output = result.data

        if agent_name == "QueryTransformAgent":
            # What the planner was actually shown about the corpus. Without this the
            # inspector cannot distinguish "the planner ignored the table" from "the
            # planner was never told a table existed".
            digest = (step_input_data or {}).get("retrieval_context") if isinstance(
                step_input_data, dict
            ) else None
            if isinstance(digest, dict):
                tables = digest.get("tables") or []
                sections.append(
                    kv_section(
                        "Corpus evidence seen",
                        {
                            "Passages sampled": digest.get("probe_chunk_count"),
                            "Queryable tables": len(tables),
                            "Table ids": [t.get("table_id") for t in tables] or None,
                            "Document types": digest.get("document_types") or None,
                        },
                    )
                )
            sections.append(
                kv_section(
                    "Classification",
                    {
                        "Retrieval intent": self._enum_text(
                            getattr(output, "retrieval_intent", None)
                        ),
                        "Retrieval strategy": self._enum_text(
                            getattr(output, "retrieval_strategy", None)
                        ),
                        "Expected answer type": self._enum_text(
                            getattr(output, "expected_answer_type", None)
                        ),
                        "Applied tools": getattr(output, "applied_tools", None),
                    },
                )
            )
            sections.append(
                text_section("Input query", getattr(step_input_data, "text", None) or step_input_data)
            )
            sections.append(text_section("Normalized query", getattr(output, "normalized_query", None)))
            for title, field in (
                ("Rewritten queries", "rewritten_queries"),
                ("Keyword queries", "keyword_queries"),
                ("Semantic queries", "semantic_queries"),
                ("Decomposed queries", "decomposed_queries"),
            ):
                values = getattr(output, field, None)
                if isinstance(values, list) and values:
                    sections.append(text_section(title, "\n".join(str(item) for item in values)))
            trace = self._compact_transformation_trace(getattr(output, "transformation_trace", None))
            if trace:
                sections.append(
                    text_section(
                        "Transformation trace",
                        "\n".join(
                            f"{entry.get('tool') or 'tool'} — {entry.get('description') or ''}".strip(" —")
                            for entry in trace
                        ),
                    )
                )
            sections.append(
                text_section("Hypothetical document (HyDE)", getattr(output, "hypothetical_document", None))
            )
            plan = getattr(output, "retrieval_plan", None)
            if plan is not None:
                sections.append(
                    kv_section(
                        "Retrieval plan",
                        {
                            "Approach": self._enum_text(plan.approach),
                            "Max hops": plan.max_hops,
                            "Answer must contain": plan.answer_contract or None,
                            "Presentation": self._enum_text(plan.presentation.layout),
                            "Presentation eligible": plan.presentation.eligible,
                            "Rationale": plan.reasoning or None,
                        },
                    )
                )
                sections.append(
                    table_section(
                        "Planned steps",
                        ["#", "Kind", "Question", "Depends on", "Table"],
                        [
                            [
                                step.id,
                                self._enum_text(step.kind),
                                step.question,
                                ", ".join(step.depends_on),
                                step.table_id or "",
                            ]
                            for step in plan.steps
                        ],
                        empty_note="The planner produced no steps; retrieval ran once.",
                    )
                )

        elif agent_name == "RetrievalAgent" and isinstance(output, RetrievalResult):
            metadata = dict(output.metadata or {})
            sections.append(
                kv_section(
                    "Probe retrieval" if is_probe else "Retrieval",
                    {
                        "Query sent": getattr(step_input_data, "text", None),
                        "Strategy": self._enum_text(
                            (getattr(step_input_data, "metadata", {}) or {}).get("retrieval_strategy")
                        ),
                        "Backend": self._format_retrieval_backend(context),
                        "Top k": (getattr(step_input_data, "parameters", {}) or {}).get("top_k"),
                        "Corpus": metadata.get("corpus_id"),
                        "Chunks returned": len(output.chunks or []),
                    },
                )
            )
            sections.append(
                chunks_section("Retrieved chunks", output.chunks, list(output.scores or []))
            )

        elif agent_name == "ReRankingAgent" and isinstance(output, RetrievalResult):
            candidates = getattr(step_input_data, "chunks", None)
            sections.append(
                kv_section(
                    "Reranking",
                    {
                        "Candidates in": len(candidates or []) if candidates is not None else None,
                        "Chunks out": len(output.chunks or []),
                    },
                )
            )
            sections.append(
                chunks_section("Reranked chunks", output.chunks, list(output.scores or []))
            )

        elif agent_name == "TableQueryAgent":
            report = dict((result.metadata or {}).get("table_query") or {})
            if not report.get("ran"):
                sections.append(
                    kv_section(
                        "Table query",
                        {"Ran": False, "Reason": report.get("reason") or "no queryable table"},
                    )
                )
            elif not has_step_detail(context, step_id):
                # Fallback only. When the agent ran it records the schema, the
                # prompt, the SQL and the returned rows against this same step;
                # this summary would merely repeat a subset of that.
                sections.append(
                    kv_section(
                        "Table query",
                        {
                            "Table": report.get("table_id"),
                            "Rows returned": report.get("row_count"),
                            "Result truncated": report.get("truncated"),
                        },
                    )
                )
                sections.append(code_section("SQL", report.get("sql")))
                sections.append(text_section("Error", report.get("error")))
            else:
                sections.append(
                    kv_section("Evidence", {"Chunks capped": report.get("chunks_capped")})
                )

        elif (
            agent_name == "GenerationAgent"
            and isinstance(output, GenerationResult)
            and not has_step_detail(context, step_id)
        ):
            # Only reached when the strategy took an early return (no context, no
            # conversation) and so never recorded its prompt.
            generation_meta = dict(output.metadata or {})
            sections.append(
                kv_section(
                    "Generation",
                    {
                        "Model": generation_meta.get("model"),
                        "Strategy": generation_meta.get("strategy"),
                        "Provider": "ollama",
                        "Temperature": generation_meta.get("temperature"),
                        "Context chunks": generation_meta.get("num_chunks"),
                        "Confidence": generation_meta.get("confidence"),
                        "Missing information": generation_meta.get("missing_information"),
                        "Citations": len(output.citations or []),
                    },
                )
            )
            sections.append(text_section("Answer", output.text))

        record_step_detail(
            context,
            step_id=step_id,
            agent_name=agent_name,
            sections=sections,
        )

    @staticmethod
    def _enum_text(value: Any) -> Optional[str]:
        """Render an enum-or-string field as the plain value the UI should show."""
        if value is None:
            return None
        if hasattr(value, "value"):
            return str(value.value)
        return str(value).split(".")[-1]

    @staticmethod
    def _serialize_chunks_for_evaluation(
        chunks: List[Any], limit: int = 10
    ) -> List[Dict[str, Any]]:
        """Convert chunk objects into compact dicts for evaluator inputs."""
        serialized: List[Dict[str, Any]] = []
        for chunk in list(chunks or [])[:limit]:
            if isinstance(chunk, Chunk):
                serialized.append(
                    {
                        "id": chunk.id,
                        "content": chunk.content,
                        "document_id": chunk.document_id,
                        "chunk_index": chunk.chunk_index,
                        "source": chunk.metadata.get("source")
                        or chunk.metadata.get("filename")
                        or chunk.document_id,
                        "filename": chunk.metadata.get("filename") or chunk.metadata.get("source"),
                        "page_start": chunk.metadata.get("page_start"),
                        "page_end": chunk.metadata.get("page_end"),
                        "source_url": chunk.metadata.get("source_url")
                        or chunk.metadata.get("page_url"),
                        "links": chunk.metadata.get("links") or [],
                    }
                )
            elif isinstance(chunk, dict):
                serialized.append(
                    {
                        "id": str(chunk.get("id") or ""),
                        "content": str(chunk.get("content") or ""),
                        "document_id": str(chunk.get("document_id") or ""),
                        "chunk_index": int(chunk.get("chunk_index") or 0),
                        "source": str(chunk.get("source") or chunk.get("filename") or ""),
                        "filename": str(chunk.get("filename") or chunk.get("source") or ""),
                        "page_start": chunk.get("page_start"),
                        "page_end": chunk.get("page_end"),
                        "source_url": chunk.get("source_url") or chunk.get("page_url"),
                        "links": chunk.get("links") or [],
                    }
                )
        return serialized

    @staticmethod
    def _build_evaluation_context(chunks: List[Any], max_chars: int = 12000) -> str:
        """Build the exact context string sent into async evaluation."""
        parts: List[str] = []
        total_chars = 0
        for chunk in list(chunks or [])[:10]:
            if isinstance(chunk, Chunk):
                chunk_id = chunk.id
                content = chunk.content
            else:
                chunk_id = str(chunk.get("id") or "")
                content = str(chunk.get("content") or "")

            piece = f"[{chunk_id}] {content.strip()}\n"
            if total_chars + len(piece) > max_chars:
                break
            parts.append(piece)
            total_chars += len(piece)
        return "\n".join(parts)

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
