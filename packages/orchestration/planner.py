"""Planner agent for building execution plans."""

from dataclasses import asdict, dataclass
from pathlib import Path
import structlog
from typing import Any, List, Optional
import json
import os
import re

from opentelemetry import trace
from packages.core.agents.base import BaseAgent
from packages.core.agents.capability import AgentCapability
from packages.core.context import ExecutionContext
from packages.core.metrics import MetricsCollector
from packages.core.registry import ToolRegistry
from packages.observability.attributes import SpanAttributes
from packages.observability.decorators import trace_agent
from packages.ingestion.decisioning import (
    ClassificationResult,
    DocumentFeatures,
    DocumentClassifierEngine,
    IngestionPolicyRouter,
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
from packages.orchestration.query_policy import QueryPolicyEngine, canonicalize_query_type
from packages.orchestration.workflow_context import WorkflowContext
from packages.retrieval.query_transform.decision_tree_executor import (
    QueryTransformDecisionTreeExecutor,
)
from packages.retrieval.reranking_decision_tree import RerankingDecisionTreeExecutor
from packages.shared.config import get_settings
from packages.shared.types import AgentInput, AgentResult, Document, Query

logger = structlog.get_logger(__name__)


from langchain_community.llms import Ollama

llm = Ollama(
    model=os.getenv("OLLAMA_MODEL", "gemma4:31b-cloud"),
    base_url=os.getenv("OLLAMA_BASE_URL", "http://localhost:11434"),
    temperature=0.0,
)

# Classifier confidence above which its category is treated as settled. Below it the
# document is ambiguous and worth an LLM opinion.
_CONCLUSIVE_CONFIDENCE = 0.75

# Structure thresholds. Deliberately low: the cost of routing a plain document through
# the composite chunker is nil (it degrades to the prose handler), while the cost of
# missing a table is a shredded grid.
_TABLE_SIGNAL = 0.05
_CODE_SIGNAL = 0.05
_HEADING_SIGNAL = 0.01

# Semantic prose splitting embeds the whole document at ingest, so it is gated on size
# as well as on the text looking like dense unstructured prose.
_SEMANTIC_MAX_BYTES = 2_000_000


def _chunker_from_signals(features, cls, chunker_chain):
    """Choose a chunker from measured document signals.

    Returns ``(chunker, reason)``, or ``(None, reason)`` when the signals are not
    conclusive and a judgement call is warranted.
    """
    if "composite" in chunker_chain:
        structure = []
        if features.table_density > _TABLE_SIGNAL:
            structure.append("tables")
        if features.code_block_density > _CODE_SIGNAL:
            structure.append("code")
        if features.heading_density > _HEADING_SIGNAL:
            structure.append("headings")
        if structure:
            return "composite", "structure:" + "+".join(structure)

    if cls.confidence >= _CONCLUSIVE_CONFIDENCE and chunker_chain:
        return chunker_chain[0], f"category:{cls.category}"

    return None, "ambiguous"


def _prose_handler_from_signals(features) -> str:
    """Pick the prose splitter: semantic for dense unstructured text, else sentences."""
    if (
        features.heading_density < _HEADING_SIGNAL
        and features.table_density < _TABLE_SIGNAL
        and features.file_size_bytes <= _SEMANTIC_MAX_BYTES
        and features.char_density_hint >= 40
    ):
        return "semantic"
    return "sentence"


QUERY_SIGNAL_PROMPT = """
You are a query analysis component for an agentic RAG system.

Infer typed planning signals from the user query. Do not choose retrieval or
generation strategies directly. You DO decide reranking by following the
reranking decision tree below. Return only valid JSON.

Query transform decision tree:
1. should_query_transform: Decide if QueryTransformAgent should run.
   - Set false when the query is already retrieval-ready:
     * query_type is factual or conceptual
     * is_query_clear is true
     * ambiguity_type is none
     * complexity is simple
     * needs_decomposition, needs_comparison, and needs_temporal_resolution are false
   - Set true when transformation adds value:
     * ambiguous or unclear queries (too_broad, multiple_meanings)
     * multi-hop, comparison, summarization, code, analytical, or exploratory queries
     * moderate or complex queries needing rewrite, expansion, or decomposition
2. query_transform_reason: Short explanation tied to the signals above.

Reranking decision tree:
1. should_rerank: Decide if reranking the retrieved chunks is worthwhile.
   - Set false for simple, unambiguous factoid lookups where the top retrieval
     score is already trustworthy.
   - Set true when ordering matters: analytical, comparison, multi-hop, code, or
     ambiguous/broad queries, or whenever precision of the top chunks is
     important.
2. need_high_precision: Only meaningful when should_rerank is true. Set true
   when the answer demands the most relevant chunks at the very top (e.g.
   multi-hop reasoning, comparisons, high-stakes precision). This enables a
   two-stage (cascading) reranker for large candidate pools.
3. rerank_model_preference: Only meaningful when should_rerank is true. Pick the
   reranker family that best fits the query:
   - low_latency      -> fast MiniLM cross-encoder, latency-sensitive queries
   - balanced         -> BGE base, good default accuracy/speed tradeoff
   - high_accuracy    -> BGE large, accuracy-critical queries
   - multilingual     -> BGE v2 m3, non-English or mixed-language data
   - code             -> code-aware reranking for code/API/documentation queries

Allowed query_type values:
- factual
- conceptual
- exploratory
- analytical
- comparison
- multi-hop
- summarization
- code
- ambiguous

Allowed ambiguity_type values:
- none
- too_broad
- multiple_meanings

Allowed complexity values:
- simple
- moderate
- complex

Allowed answer_shape values:
- factoid
- explanatory
- comparison
- summary
- code

Allowed domain values:
- general
- code
- financial
- temporal

Return JSON with this schema:
{
  "query_type": "<allowed query_type>",
  "is_query_clear": true,
  "ambiguity_type": "<allowed ambiguity_type>",
  "complexity": "<allowed complexity>",
  "answer_shape": "<allowed answer_shape>",
  "domain": "<allowed domain>",
  "needs_decomposition": false,
  "needs_comparison": false,
  "needs_temporal_resolution": false,
  "need_diversity": false,
  "should_query_transform": true,
  "query_transform_reason": "short explanation of the query transform decision",
  "should_rerank": true,
  "need_high_precision": false,
  "rerank_model_preference": "<allowed rerank_model_preference>",
  "rerank_reason": "short explanation of the reranking decision",
  "planner_confidence": 0.75,
  "reason": "short explanation"
}

Allowed rerank_model_preference values:
- low_latency
- balanced
- high_accuracy
- multilingual
- code
"""


def _extract_json_object(text: str) -> str:
    candidates = [
        re.search(r"```json\s*(.*?)\s*```", text, re.DOTALL),
        re.search(r"```\s*(.*?)\s*```", text, re.DOTALL),
    ]
    for match in candidates:
        if match:
            return match.group(1).strip()

    start = text.find("{")
    end = text.rfind("}")
    if start != -1 and end != -1 and end > start:
        return text[start : end + 1].strip()
    return text.strip()


def _is_supported_reranker_model(model_name: str) -> bool:
    if model_name in {
        "cross-encoder/ms-marco-MiniLM-L-6-v2",
        "bge-reranker-base",
        "bge-reranker-large",
        "bge-reranker-v2-m3",
        "code_aware",
        "bedrock_default",
    }:
        return True
    return model_name.startswith("bedrock:") or model_name.startswith("arn:aws")


@dataclass
class QueryPlanningSignals:
    """Typed query-state used by the code-owned planner policy."""

    query_type: str
    is_query_clear: bool = True
    ambiguity_type: str = "none"
    complexity: str = "simple"
    answer_shape: str = "explanatory"
    domain: str = "general"
    needs_decomposition: bool = False
    needs_comparison: bool = False
    needs_temporal_resolution: bool = False
    need_diversity: bool = False
    should_query_transform: bool = True
    query_transform_reason: str = ""
    should_rerank: bool = False
    need_high_precision: bool = False
    rerank_model_preference: str = "balanced"
    rerank_reason: str = ""
    signals_from_llm: bool = False
    planner_confidence: float = 0.5
    reason: str = ""

    def to_dict(self) -> dict[str, Any]:
        """Convert planning signals to a JSON-serializable dict."""
        return asdict(self)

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
        self.qt_decision_executor = QueryTransformDecisionTreeExecutor()
        self.rerank_decision_executor = RerankingDecisionTreeExecutor()
        self.classifier = DocumentClassifierEngine()
        self.query_policy_engine = QueryPolicyEngine()
        policy_path = Path("configs/ingestion_dynamic.yaml")
        if not policy_path.exists():
            project_root = Path(__file__).resolve().parents[2]
            candidate = project_root / "configs" / "ingestion_dynamic.yaml"
            if candidate.exists():
                policy_path = candidate
        self.router = IngestionPolicyRouter(str(policy_path))
        self._register_ingestion_tools(tool_registry)

    @staticmethod
    def _features_from_dict(features: dict[str, Any]) -> DocumentFeatures:
        """Build a strongly-typed feature object from planner tool output."""
        return DocumentFeatures(
            path=str(features.get("path", "")),
            extension=str(features.get("extension", "")),
            mime_type=str(features.get("mime_type", "application/octet-stream")),
            file_size_bytes=int(features.get("file_size_bytes", 0) or 0),
            text_sample=str(features.get("text_sample", "")),
            page_count_hint=int(features.get("page_count_hint", 0) or 0),
            char_density_hint=float(features.get("char_density_hint", 0.0) or 0.0),
            heading_density=float(features.get("heading_density", 0.0) or 0.0),
            table_density=float(features.get("table_density", 0.0) or 0.0),
            image_ratio_hint=float(features.get("image_ratio_hint", 0.0) or 0.0),
            citation_density=float(features.get("citation_density", 0.0) or 0.0),
            code_block_density=float(features.get("code_block_density", 0.0) or 0.0),
            ocr_confidence_hint=float(features.get("ocr_confidence_hint", 0.0) or 0.0),
            metadata=dict(features.get("metadata", {}) or {}),
        )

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

    @staticmethod
    def _set_span_attr_json(key: str, value: Any) -> None:
        """Set JSON-serialized attribute on active span if tracing is active."""
        span = trace.get_current_span()
        if not span or not span.is_recording():
            return
        try:
            span.set_attribute(key, json.dumps(value, default=str)[:4000])
        except Exception:
            span.set_attribute(key, str(value)[:4000])

    @trace_agent(name="PlannerAgent")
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
        
        query_type = getattr(query, "query_type", None)

        if query_type is None:
            query_type = query.metadata.get("query_type", "conceptual") if hasattr(query, "metadata") else "conceptual"

        strategy = self.build_retrieval_strategy_with_llm(
            query_text=query.text,
            query_type=str(query_type),
        )
        plan.metadata["query_signals"] = strategy.get("query_signals", {})
        plan.metadata["strategy_reason"] = strategy.get("reason", "")
        self._set_span_attr_json("rag.planner.query_signals", strategy.get("query_signals", {}))
        self._set_span_attr_json("rag.planner.strategy", strategy)

        # Validate query transform decisions
        qt_decisions = strategy["query_transform"]
        if not self.qt_decision_executor.validate_decisions(qt_decisions):
            self.logger.warning(
                "query_transform_decisions_invalid",
                decisions=qt_decisions,
                message="LLM decisions are inconsistent with flowchart rules"
            )

        query_signals = strategy.get("query_signals", {})
        skip_transform, skip_reason = self._resolve_query_transform_skip(query_signals)
        plan.metadata["query_transform_skipped"] = skip_transform
        if skip_transform:
            plan.metadata["query_transform_skip_reason"] = skip_reason
            self.logger.info(
                "query_transform_skipped",
                query_id=query.id,
                reason=skip_reason,
                query_type=strategy.get("query_type"),
            )

        # Step 1a: Optional probe retrieval. A wide, un-reranked pass whose only job
        # is to tell the transform stage what the corpus actually holds — which
        # documents bear on the question, and whether any of them is a queryable
        # table. Without it the transform stage plans from the query text alone and
        # cannot know a table exists, let alone that it is the answer.
        #
        # Tied to the transform step: when the transform is skipped as unnecessary,
        # nothing downstream would read the digest, so the probe is pure cost.
        probe_step = None
        planning_settings = get_settings().planning
        if not skip_transform and planning_settings.probe_enabled:
            # The marker lives in input_data, not parameters: a dependency-free
            # RetrievalAgent step is handed `workflow_context.query` directly and
            # never reads input_data, so this stays a plan annotation and cannot
            # leak into the parameters a retrieval strategy receives.
            probe_step = plan.add_step(
                agent_name="RetrievalAgent",
                input_data={"query": query.text, "probe": True},
                parameters={
                    "strategy": strategy["retrieval"]["retrieval_type"],
                    "top_k": planning_settings.probe_top_k,
                },
            )
            plan.metadata["probe_retrieval"] = True

        query_transform_step = None
        if not skip_transform:
            # Grounded planning needs the digest, which only exists when a probe ran.
            qt_tool_config = self.qt_decision_executor.build_tool_config(
                qt_decisions,
                planning_enabled=probe_step is not None
                and planning_settings.planning_enabled,
            )
            query_transform_step = plan.add_step(
                agent_name="QueryTransformAgent",
                input_data={
                    "query": query.text,
                    "conversation_history": list(
                        query.metadata.get("conversation_history", [])
                    ),
                },
                dependencies=[probe_step.step_id] if probe_step is not None else [],
                parameters={
                    "query_type": strategy["query_type"],
                    "is_query_clear": qt_decisions["is_query_clear"],
                    "ambiguity_type": qt_decisions["ambiguity_type"],
                    "clarity_transformation": qt_decisions["clarity_transformation"],
                    "type_transformation": qt_decisions["type_transformation"],
                    "tool_config": qt_tool_config.model_dump(),
                    "query_variants": strategy["retrieval"]["query_variants"],
                    "split_k_across_variants": strategy["retrieval"]["split_k_across_variants"],
                },
            )

        # Step 2: Retrieval
        retrieval_dependencies = (
            [query_transform_step.step_id] if query_transform_step is not None else []
        )
        retrieval_step = plan.add_step(
            agent_name="RetrievalAgent",
            input_data={"query": query.text},
            dependencies=retrieval_dependencies,
            parameters={
                "strategy": strategy["retrieval"]["retrieval_type"],
                "top_k": strategy["retrieval"]["initial_k"],
                "use_mmr": strategy["mmr"]["enabled"],
                "fetch_k": strategy["mmr"]["fetch_k"],
                "lambda_mult": strategy["mmr"]["lambda_mult"],
            },
        )

        current_step = retrieval_step

        # Step 3: Optional Reranking
        if strategy["reranking"]["enabled"]:
            rerank_step = plan.add_step(
                agent_name="ReRankingAgent",
                input_data={},
                dependencies=[current_step.step_id],
                parameters={
                    "strategy": strategy["reranking"]["mode"],
                    "candidate_k": strategy["reranking"]["candidate_k"],
                    "model": strategy["reranking"]["model"],
                },
            )
            current_step = rerank_step

        # Step 3b: Optional table query. Added unconditionally because the plan is
        # built before retrieval runs, so there is no way to know yet whether a
        # queryable table is relevant. The agent self-disables when none of the
        # retrieved chunks describes one, which costs a single no-op call on a
        # prose question and avoids a second planning pass.
        if get_settings().table.query_enabled:
            table_step = plan.add_step(
                agent_name="TableQueryAgent",
                input_data={"query": query.text},
                dependencies=[current_step.step_id],
                parameters={},
            )
            current_step = table_step

        # Step 4: Generation
        plan.add_step(
            agent_name="GenerationAgent",
            input_data={
                "query": query.text,
                "conversation_history": list(query.metadata.get("conversation_history", [])),
                "response_style": query.metadata.get("response_style", "concise"),
            },
            dependencies=[current_step.step_id],
            parameters={
                "strategy": strategy["generation"]["strategy"],
                "final_k": strategy["context"]["final_k"],
                "token_budget_constrained": strategy["context"]["token_budget_constrained"],
                "compression_enabled": strategy["context"]["compression_enabled"],
                "long_context_available": strategy["context"]["long_context_available"],
            },
        )

        plan.estimated_cost = await self._estimate_cost(plan)
        plan.estimated_latency = await self._estimate_latency(plan)

        self.logger.info(
            "query_plan_built",
            plan_id=plan.plan_id,
            steps=len(plan.steps),
            query_type=query_type,
            strategy=strategy,
            estimated_cost=plan.estimated_cost,
            estimated_latency=plan.estimated_latency,
        )

        return plan

    async def build_seed_retrieval_plan(
        self,
        query: Query,
        workflow_context: WorkflowContext,
        context: ExecutionContext,
    ) -> ExecutionPlan:
        """Build a retrieval-only plan to seed a deep research run.

        Used by the "deep only" mode, which answers with the deep research agent
        instead of the single pass. That agent does its own query decomposition
        and generation, so the only thing worth running first is retrieval —
        those chunks become its hop-1 evidence pool for a few hundred
        milliseconds of work.

        Deliberately does **not** call ``build_retrieval_strategy_with_llm``.
        That is an LLM round-trip whose output only parameterises the query
        transform, generation and context steps this plan omits, so paying for it
        here would defeat the purpose of the mode. Parameters come from the
        request instead.

        Args:
            query: User query.
            workflow_context: Workflow context.
            context: Execution context.

        Returns:
            An ExecutionPlan with a RetrievalAgent step and, unless the request
            opted out, a ReRankingAgent step.
        """
        _ = (workflow_context, context)

        params = dict(getattr(query, "parameters", {}) or {})
        plan = ExecutionPlan(execution_mode=ExecutionMode.ASYNC)
        plan.metadata["seed_retrieval_only"] = True
        plan.metadata["query_transform_skipped"] = True
        plan.metadata["query_transform_skip_reason"] = (
            "Deep research only — the deep agent decomposes the original query itself."
        )

        top_k = params.get("top_k")
        try:
            top_k = max(1, int(top_k))
        except (TypeError, ValueError):
            top_k = 8

        retrieval_step = plan.add_step(
            agent_name="RetrievalAgent",
            input_data={"query": query.text},
            parameters={
                "strategy": str(params.get("retrieval_strategy") or "hybrid"),
                "top_k": top_k,
            },
        )

        # ReRankingAgent falls back to its own default strategy when unset.
        if params.get("rerank", True):
            plan.add_step(
                agent_name="ReRankingAgent",
                input_data={},
                dependencies=[retrieval_step.step_id],
                parameters={"candidate_k": top_k},
            )

        plan.estimated_cost = await self._estimate_cost(plan)
        plan.estimated_latency = await self._estimate_latency(plan)

        self.logger.info(
            "seed_retrieval_plan_built",
            plan_id=plan.plan_id,
            steps=len(plan.steps),
            top_k=top_k,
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

        # ---- Agentic planner step: use tools to gather signals before selecting.
        features_tool = self.tool_registry.get_tool("detect_document_features")
        pdf_text_tool = self.tool_registry.get_tool("infer_pdf_textuality")
        summarize_tool = self.tool_registry.get_tool("summarize_routing_signals")

        raw_features = features_tool.run(path=str(source_path))
        features = self._features_from_dict(raw_features)
        pdf_textuality = pdf_text_tool.run(path=str(source_path)) if raw_features.get("extension") == "pdf" else {}
        signals = summarize_tool.run(features=raw_features, pdf_textuality=pdf_textuality)

        # Document evaluation mode:
        # - heuristic: rules-only classification
        # - hybrid: heuristic signals + LLM final classification
        evaluation_mode = os.environ.get("INGESTION_EVALUATION_MODE", "hybrid").lower()
        cls = self.classifier.classify(features)
        llm_decision = None

        # Compute initial candidate chains using heuristic category.
        routing = self.router.route(features, cls)
        parser_chain = list(routing.parser_candidates) + list(routing.fallback_chain)
        chunker_chain = list(routing.chunker_candidates)

        # Strategy selection stays in planner: choose first viable candidate; allow signal-based override.
        selected_parser = parser_chain[0] if parser_chain else "unstructured"
        selected_chunker = chunker_chain[0] if chunker_chain else "fixed"

        if signals.get("pdf_is_textual") is False and "pytesseract" in parser_chain:
            selected_parser = "pytesseract"
        # Broken embedded fonts (e.g. legacy rupee fonts) corrupt symbols for every
        # text extractor; force the font-aware pymupdf parser which repairs them.
        if signals.get("has_broken_fonts"):
            selected_parser = "pymupdf"
            if "pymupdf" not in parser_chain:
                parser_chain = ["pymupdf"] + parser_chain
        # Decide the chunker from measured signals where they are conclusive. A
        # document with detectable tables, code or headings does not need an
        # opinion, and skipping the call keeps ingestion reproducible.
        signal_chunker, chunker_reason = _chunker_from_signals(
            features, cls, chunker_chain
        )
        if signal_chunker:
            selected_chunker = signal_chunker

        # Optional hybrid evaluation loop:
        # LLM performs final document classification using heuristic signals,
        # and can also propose parser/chunker; planner validates against candidates.
        # The LLM is consulted only when the signals did not decide. Running it on
        # every document costs a per-document round trip and makes the same file
        # chunk differently between runs.
        if evaluation_mode == "hybrid" and signal_chunker is None:
            try:
                llm_tool = self.tool_registry.get_tool("llm_select_ingestion_strategies")
                llm_decision = llm_tool.run(
                    document_path=str(source_path),
                    document_category=cls.category,
                    signals=signals,
                    parser_candidates=parser_chain,
                    chunker_candidates=chunker_chain,
                )
                proposed_document_type = llm_decision.get("document_type")
                if isinstance(proposed_document_type, str):
                    policy_categories = set((self.router.policy.get("categories") or {}).keys())
                    if proposed_document_type in policy_categories:
                        cls = ClassificationResult(
                            category=proposed_document_type,  # type: ignore[arg-type]
                            confidence=cls.confidence,
                            signals=cls.signals,
                            labels={**cls.labels, "classification_mode": "hybrid_llm_final"},
                        )
                        # Rebuild candidates from final LLM document type.
                        routing = self.router.route(features, cls)
                        parser_chain = list(routing.parser_candidates) + list(routing.fallback_chain)
                        chunker_chain = list(routing.chunker_candidates)
                        # Keep previously selected fallback defaults but ensure they stay valid.
                        if selected_parser not in parser_chain and parser_chain:
                            selected_parser = parser_chain[0]
                        if selected_chunker not in chunker_chain and chunker_chain:
                            selected_chunker = chunker_chain[0]
                proposed_parser = llm_decision.get("parser_strategy")
                proposed_chunker = llm_decision.get("chunking_strategy")
                if proposed_parser in parser_chain:
                    selected_parser = proposed_parser
                if proposed_chunker in chunker_chain:
                    selected_chunker = proposed_chunker
            except Exception as exc:
                self.logger.warning("hybrid_evaluation_unavailable_falling_back", error=str(exc))

        # Broken-font repair is deterministic and must not be overridden by the LLM.
        if signals.get("has_broken_fonts"):
            selected_parser = "pymupdf"
        # Same rule for the chunker: a measured signal beats a suggestion. Without
        # this the LLM could replace a structure-driven choice with a plain splitter
        # and quietly shred the tables it was chosen to protect.
        if signal_chunker and selected_chunker != signal_chunker:
            self.logger.info(
                "chunker_llm_proposal_overridden_by_signals",
                proposed=selected_chunker,
                selected=signal_chunker,
                reason=chunker_reason,
            )
            selected_chunker = signal_chunker

        self.logger.info(
            "ingestion_execution_plan_created",
            source_path=str(source_path),
            evaluation_mode=evaluation_mode,
            # Why this chunker, and whether an LLM was involved at all — so a past
            # ingestion decision can be explained without re-running it.
            chunker_reason=chunker_reason,
            chunker_decided_by="signals" if signal_chunker else "llm_or_default",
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
        # Mirror planner decisions into tracing attributes for Phoenix filtering.
        span = trace.get_current_span()
        if span and span.is_recording():
            span.set_attribute(SpanAttributes.INGESTION_EVALUATION_MODE, evaluation_mode)
            span.set_attribute(SpanAttributes.INGESTION_SOURCE_PATH, str(source_path))
            span.set_attribute(SpanAttributes.INGESTION_FILE_EXTENSION, features.extension)
            span.set_attribute(SpanAttributes.INGESTION_MIME_TYPE, features.mime_type)
            span.set_attribute(SpanAttributes.INGESTION_DOCUMENT_CATEGORY, cls.category)
            span.set_attribute(SpanAttributes.INGESTION_CLASSIFICATION_CONFIDENCE, float(cls.confidence))
            span.set_attribute(SpanAttributes.INGESTION_PARSER_STRATEGY, selected_parser)
            span.set_attribute(SpanAttributes.INGESTION_CHUNKING_STRATEGY, selected_chunker)
            span.set_attribute(SpanAttributes.INGESTION_EMBEDDING_STRATEGY, "bge_multilingual")
            span.set_attribute(SpanAttributes.INGESTION_REQUIRE_OCR, bool(routing.require_ocr))
            span.set_attribute(SpanAttributes.INGESTION_TABLE_MODE, routing.table_mode)
            span.set_attribute(SpanAttributes.INGESTION_MULTIMODAL_MODE, routing.multimodal_mode)
            self._set_span_attr_json(SpanAttributes.INGESTION_DOCUMENT_FEATURES, raw_features)
            self._set_span_attr_json(SpanAttributes.INGESTION_CLASSIFICATION_SIGNALS, cls.signals)
            self._set_span_attr_json(SpanAttributes.INGESTION_CLASSIFICATION_LABELS, cls.labels)
            self._set_span_attr_json(SpanAttributes.INGESTION_PARSER_CHAIN, parser_chain)
            self._set_span_attr_json(SpanAttributes.INGESTION_CHUNKER_CHAIN, chunker_chain)
            self._set_span_attr_json(SpanAttributes.INGESTION_PLANNER_SIGNALS, signals)
            self._set_span_attr_json(
                SpanAttributes.INGESTION_PLANNER_TOOLS,
                [features_tool.name, pdf_text_tool.name, summarize_tool.name],
            )
            self._set_span_attr_json(SpanAttributes.INGESTION_LLM_DECISION, llm_decision or {})

        # Create execution plan
        plan = ExecutionPlan(execution_mode=ExecutionMode.ASYNC)

        # Step 1: Parsing
        parse_step = plan.add_step(
            agent_name="ParsingAgent",
            input_data={"documents": normalized_docs},
            parameters={"strategy": selected_parser},
        )

        # Step 2: Chunking.
        # No chunk_size is forced here: hardcoding one overrode the tuned defaults of
        # late_chunking, structure_aware and html_aware (1024) with 512, and was
        # ignored outright by semantic and hierarchical. Each strategy keeps its own
        # default unless a caller overrides it.
        chunk_parameters: Dict[str, Any] = {
            "strategy": selected_chunker,
            "prose_handler": _prose_handler_from_signals(features),
        }
        # Remaining candidates, so a failing strategy can fall back instead of
        # taking the whole ingestion down with it.
        chunk_parameters["fallback_chunkers"] = [
            c for c in chunker_chain if c != selected_chunker
        ]
        chunk_step = plan.add_step(
            agent_name="ChunkingAgent",
            input_data={},
            dependencies=[parse_step.step_id],
            parameters=chunk_parameters,
        )
        
        # Step 3: Persist chunk text to Elasticsearch (BM25; config from .env only)
        plan.add_step(
            agent_name="SparseIndexAgent",
            input_data={},
            dependencies=[chunk_step.step_id],
            parameters={},
        )

        # Step 4: Embedding
        embed_step = plan.add_step(
            agent_name="EmbeddingAgent",
            input_data={},
            dependencies=[chunk_step.step_id],
            parameters={"strategy": "bge_multilingual", "model_name": "BAAI/bge-m3"},
        )

        # Step 5: Persist to vector store (Qdrant) — unchanged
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

        self._set_span_attr_json(
            SpanAttributes.INGESTION_PLAN_STEPS,
            [
                {
                    "agent_name": step.agent_name,
                    "step_id": str(step.step_id),
                    "dependencies": [str(dep_id) for dep_id in step.dependencies],
                    "parameters": dict(step.parameters or {}),
                }
                for step in plan.steps
            ],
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


    def build_retrieval_strategy_with_llm(
        self,
        query_text: str,
        query_type: str,
    ) -> dict:
        """Infer typed signals with the LLM, then choose a strategy in code."""
        signals = self._infer_query_signals_with_llm(
            query_text=query_text,
            query_type=query_type,
        )
        strategy = self._select_strategy_from_signals(signals)
        strategy["query_signals"] = signals.to_dict()
        self._apply_llm_query_transform_decision(strategy, signals)
        self._apply_llm_reranking_decision(strategy, signals)
        return self.validate_strategy(strategy)

    def _resolve_query_transform_skip(self, query_signals: dict[str, Any]) -> tuple[bool, str]:
        """Resolve whether to skip QueryTransformAgent from LLM or policy fallback."""
        if query_signals.get("signals_from_llm") and self.query_policy_engine.validate_query_transform_decision(
            query_signals
        ):
            should_transform = bool(query_signals.get("should_query_transform", True))
            skip_transform = not should_transform
            skip_reason = str(query_signals.get("query_transform_reason", "") or "")
            if skip_transform and not skip_reason:
                skip_reason = (
                    f"LLM skipped query transform for clear "
                    f"{query_signals.get('query_type', 'unknown')} query."
                )
            return skip_transform, skip_reason

        if query_signals.get("signals_from_llm"):
            self.logger.warning(
                "query_transform_decision_invalid",
                query_signals=query_signals,
                message="LLM query transform decision failed validation; using policy fallback",
            )

        return self.query_policy_engine.should_skip_query_transform(query_signals)

    def _apply_llm_query_transform_decision(
        self,
        strategy: dict[str, Any],
        signals: QueryPlanningSignals,
    ) -> None:
        """Record the LLM query-transform decision on the strategy when valid."""
        if not signals.signals_from_llm:
            self.logger.info(
                "query_transform_decision_skipped",
                message="LLM signals unavailable; query transform skip uses policy at plan time",
            )
            return

        if not self.query_policy_engine.validate_query_transform_decision(signals):
            self.logger.warning(
                "query_transform_decisions_invalid",
                should_query_transform=signals.should_query_transform,
                message="LLM query transform decision failed validation; policy fallback at plan time",
            )
            return

        strategy.setdefault("query_transform", {})
        strategy["query_transform"]["should_run"] = signals.should_query_transform
        strategy["query_transform"]["skip_reason"] = signals.query_transform_reason

    def _apply_llm_reranking_decision(
        self,
        strategy: dict[str, Any],
        signals: QueryPlanningSignals,
    ) -> None:
        """Override the policy reranking block with the LLM decision-tree result.

        Falls back to the policy-derived reranking block when the LLM was
        unavailable (heuristic signals) or the decision fails the decision-tree
        validation rules.
        """
        if not signals.signals_from_llm:
            self.logger.info(
                "reranking_decision_skipped",
                message="LLM signals unavailable; keeping policy reranking decision",
            )
            return

        rerank_decisions = {
            "should_rerank": signals.should_rerank,
            "need_high_precision": signals.need_high_precision,
            "rerank_model_preference": signals.rerank_model_preference,
        }

        if not self.rerank_decision_executor.validate_decisions(rerank_decisions):
            self.logger.warning(
                "reranking_decisions_invalid",
                decisions=rerank_decisions,
                message="LLM reranking decision failed validation; keeping policy default",
            )
            return

        initial_k = int(strategy.get("retrieval", {}).get("initial_k", 20) or 20)
        query_type = str(strategy.get("query_type", signals.query_type))
        strategy["reranking"] = self.rerank_decision_executor.build_reranking_config(
            rerank_decisions,
            initial_k=initial_k,
            query_type=query_type,
        )

    def _infer_query_signals_with_llm(
        self,
        *,
        query_text: str,
        query_type: str,
    ) -> QueryPlanningSignals:
        """Ask the LLM for typed query signals instead of a full execution plan."""
        prompt = f"""{QUERY_SIGNAL_PROMPT}

User query:
{query_text}

Caller-provided query type hint:
{query_type}
"""
        response = llm.invoke(prompt)
        llm_response = getattr(response, "content", None)
        if not isinstance(llm_response, str) or not llm_response.strip():
            llm_response = str(response)

        if not llm_response or not llm_response.strip():
            logger.warning(
                "planner_signal_llm_empty_response",
                query_text=query_text,
                query_type=query_type,
            )
            return self._fallback_query_signals(query_text=query_text, query_type=query_type)

        json_str = re.sub(r"//.*", "", _extract_json_object(llm_response))
        try:
            parsed = json.loads(json_str)
        except json.JSONDecodeError:
            logger.warning(
                "planner_signal_llm_json_parse_failed",
                query_text=query_text,
                query_type=query_type,
                response_preview=llm_response[:200],
            )
            return self._fallback_query_signals(query_text=query_text, query_type=query_type)

        return self._normalize_query_signals(parsed, query_text=query_text, query_type=query_type)

    def _fallback_query_signals(
        self,
        *,
        query_text: str,
        query_type: str,
    ) -> QueryPlanningSignals:
        """Heuristic query-state extraction when the LLM is unavailable."""
        raw_hint = self._canonicalize_query_type(query_type)
        text = query_text.lower()

        inferred_type = raw_hint
        if any(token in text for token in ["compare", "difference", "versus", " vs "]):
            inferred_type = "comparison"
        elif any(token in text for token in ["summarize", "summary", "overview"]):
            inferred_type = "summarization"
        elif any(token in text for token in ["code", "api", "function", "class", "stack trace"]):
            inferred_type = "code"
        elif any(token in text for token in [" and ", " then ", "after", "before", "across"]):
            inferred_type = "multi-hop" if raw_hint == "conceptual" else raw_hint
        elif any(
            token in text
            for token in ["how many", "what is", "which", "when", "who", "list"]
        ):
            inferred_type = "factual" if raw_hint == "conceptual" else raw_hint

        needs_temporal = any(
            token in text
            for token in ["today", "latest", "recent", "before", "after", "when", "current"]
        )
        needs_comparison = inferred_type == "comparison"
        needs_decomposition = inferred_type == "multi-hop"
        ambiguity_type = "multiple_meanings" if any(
            token in text for token in ["bank", "apple", "python", "java"]
        ) and len(text.split()) <= 4 else "none"
        if any(token in text for token in ["types", "options", "benefits"]) and len(text.split()) > 10:
            ambiguity_type = "too_broad"

        complexity = "complex" if needs_decomposition else "moderate" if len(text.split()) > 10 else "simple"
        answer_shape = {
            "comparison": "comparison",
            "summarization": "summary",
            "code": "code",
            "factual": "factoid",
        }.get(inferred_type, "explanatory")
        domain = "code" if inferred_type == "code" else "financial" if "bank" in text else "temporal" if needs_temporal else "general"

        should_rerank = inferred_type in {"analytical", "comparison", "multi-hop", "code"} or ambiguity_type != "none"
        need_high_precision = inferred_type in {"multi-hop", "comparison", "analytical"}
        rerank_model_preference = "code" if inferred_type == "code" else "balanced"

        fallback_signals = {
            "query_type": inferred_type,
            "is_query_clear": ambiguity_type == "none",
            "ambiguity_type": ambiguity_type,
            "complexity": complexity,
            "needs_decomposition": needs_decomposition,
            "needs_comparison": needs_comparison,
            "needs_temporal_resolution": needs_temporal,
        }
        policy_skip, policy_skip_reason = self.query_policy_engine.should_skip_query_transform(
            fallback_signals
        )
        should_query_transform = not policy_skip

        return QueryPlanningSignals(
            query_type=inferred_type,
            is_query_clear=ambiguity_type == "none",
            ambiguity_type=ambiguity_type,
            complexity=complexity,
            answer_shape=answer_shape,
            domain=domain,
            needs_decomposition=needs_decomposition,
            needs_comparison=needs_comparison,
            needs_temporal_resolution=needs_temporal,
            need_diversity=inferred_type in {"conceptual", "exploratory", "summarization"},
            should_query_transform=should_query_transform,
            query_transform_reason=(
                policy_skip_reason.replace("Skipped query transform", "Skipped query transform (heuristic)")
                if policy_skip
                else "Heuristic fallback: query transform required."
            ),
            should_rerank=should_rerank,
            need_high_precision=need_high_precision,
            rerank_model_preference=rerank_model_preference,
            rerank_reason="Heuristic fallback reranking decision.",
            planner_confidence=0.45,
            reason="Heuristic fallback signals used because query-signal inference was unavailable.",
        )

    def _normalize_query_signals(
        self,
        raw: dict[str, Any],
        *,
        query_text: str,
        query_type: str,
    ) -> QueryPlanningSignals:
        """Normalize LLM-extracted query signals into a strict internal schema."""
        fallback = self._fallback_query_signals(query_text=query_text, query_type=query_type)
        normalized_query_type = self._canonicalize_query_type(
            str(raw.get("query_type", fallback.query_type))
        )
        ambiguity_type = str(raw.get("ambiguity_type", fallback.ambiguity_type))
        if ambiguity_type not in {"none", "too_broad", "multiple_meanings"}:
            ambiguity_type = fallback.ambiguity_type

        complexity = str(raw.get("complexity", fallback.complexity))
        if complexity not in {"simple", "moderate", "complex"}:
            complexity = fallback.complexity

        answer_shape = str(raw.get("answer_shape", fallback.answer_shape))
        if answer_shape not in {"factoid", "explanatory", "comparison", "summary", "code"}:
            answer_shape = fallback.answer_shape

        domain = str(raw.get("domain", fallback.domain))
        if domain not in {"general", "code", "financial", "temporal"}:
            domain = fallback.domain

        planner_confidence = float(raw.get("planner_confidence", fallback.planner_confidence) or 0.0)
        planner_confidence = min(max(planner_confidence, 0.0), 1.0)

        rerank_model_preference = str(
            raw.get("rerank_model_preference", fallback.rerank_model_preference)
        ).lower()
        if rerank_model_preference not in {
            "low_latency",
            "balanced",
            "high_accuracy",
            "multilingual",
            "code",
        }:
            rerank_model_preference = fallback.rerank_model_preference

        normalized_signals = {
            "query_type": normalized_query_type,
            "is_query_clear": bool(raw.get("is_query_clear", fallback.is_query_clear)),
            "ambiguity_type": ambiguity_type,
            "complexity": complexity,
            "needs_decomposition": bool(raw.get("needs_decomposition", fallback.needs_decomposition)),
            "needs_comparison": bool(raw.get("needs_comparison", fallback.needs_comparison)),
            "needs_temporal_resolution": bool(
                raw.get("needs_temporal_resolution", fallback.needs_temporal_resolution)
            ),
        }
        if "should_query_transform" in raw:
            should_query_transform = bool(raw.get("should_query_transform"))
        else:
            policy_skip, _ = self.query_policy_engine.should_skip_query_transform(normalized_signals)
            should_query_transform = not policy_skip

        return QueryPlanningSignals(
            query_type=normalized_query_type,
            is_query_clear=bool(raw.get("is_query_clear", fallback.is_query_clear)),
            ambiguity_type=ambiguity_type,
            complexity=complexity,
            answer_shape=answer_shape,
            domain=domain,
            needs_decomposition=bool(raw.get("needs_decomposition", fallback.needs_decomposition)),
            needs_comparison=bool(raw.get("needs_comparison", fallback.needs_comparison)),
            needs_temporal_resolution=bool(
                raw.get("needs_temporal_resolution", fallback.needs_temporal_resolution)
            ),
            need_diversity=bool(raw.get("need_diversity", fallback.need_diversity)),
            should_query_transform=should_query_transform,
            query_transform_reason=str(
                raw.get("query_transform_reason", fallback.query_transform_reason)
            ),
            should_rerank=bool(raw.get("should_rerank", fallback.should_rerank)),
            need_high_precision=bool(raw.get("need_high_precision", fallback.need_high_precision)),
            rerank_model_preference=rerank_model_preference,
            rerank_reason=str(raw.get("rerank_reason", fallback.rerank_reason)),
            signals_from_llm=True,
            planner_confidence=planner_confidence,
            reason=str(raw.get("reason", fallback.reason)),
        )

    @staticmethod
    def _canonicalize_query_type(query_type: str) -> str:
        """Normalize caller or LLM query-family labels to planner-supported values."""
        return canonicalize_query_type(query_type)

    def _select_strategy_from_signals(self, signals: QueryPlanningSignals) -> dict[str, Any]:
        """Choose execution strategy from the declarative query-policy engine."""
        return self.query_policy_engine.select_strategy(signals)
    
    
    def validate_strategy(self, strategy: dict) -> dict:
        query_transform = strategy.get("query_transform", {})
        retrieval = strategy.get("retrieval", {})
        mmr = strategy.get("mmr", {})
        reranking = strategy.get("reranking", {})
        context = strategy.get("context", {})
        generation = strategy.get("generation", {})
        query_signals = strategy.get("query_signals", {})

        # Validate query transform
        is_query_clear = bool(query_transform.get("is_query_clear", True))
        ambiguity_type = query_transform.get("ambiguity_type", "none")
        if ambiguity_type not in ["none", "too_broad", "multiple_meanings"]:
            ambiguity_type = "none"
        
        clarity_transformation = query_transform.get("clarity_transformation", "none")
        if clarity_transformation not in ["none", "narrow_scope", "generate_variants"]:
            clarity_transformation = "none"
        
        type_transformation = query_transform.get("type_transformation", "semantic_rewrite")
        allowed_transformations = [
            "keyword_expansion",
            "semantic_rewrite",
            "sub_query_decomposition",
            "comparison_query_generation",
            "summary_focused_rewrite",
            "technical_entity_extraction"
        ]
        if type_transformation not in allowed_transformations:
            type_transformation = "semantic_rewrite"

        retrieval_type = retrieval.get("retrieval_type", "hybrid")
        if retrieval_type not in ["sparse", "dense", "hybrid"]:
            retrieval_type = "hybrid"

        initial_k = int(retrieval.get("initial_k", 20))
        initial_k = min(max(initial_k, 5), 100)

        mmr_enabled = bool(mmr.get("enabled", False))
        mmr_fetch_k = initial_k if mmr_enabled else None
        mmr_lambda = float(mmr.get("lambda_mult", 0.7)) if mmr_enabled else None
        if mmr_lambda is not None:
            mmr_lambda = min(max(mmr_lambda, 0.5), 0.8)

        rerank_enabled = bool(reranking.get("enabled", False))

        if rerank_enabled:
            candidate_k = int(reranking.get("candidate_k", initial_k))
            candidate_k = min(max(candidate_k, 5), initial_k)

            mode = reranking.get("mode", "single")
            if mode not in ["single", "cascading"]:
                mode = "single"

            model = reranking.get("model", "cross-encoder/ms-marco-MiniLM-L-6-v2")
            if not _is_supported_reranker_model(str(model)):
                model = "cross-encoder/ms-marco-MiniLM-L-6-v2"
        else:
            candidate_k = None
            mode = "none"
            model = "none"

        final_k = context.get("final_k")
        if final_k is None:
            final_k = 10
        else:
            final_k = int(final_k)
        final_k = min(max(final_k, 3), 50)

        raw_generation_strategy = generation.get("strategy", "clear_explanatory_answer")
        generation_strategy_aliases = {
            "concise_grounded_answer": "standard",
            "clear_explanatory_answer": "standard",
            "reasoned_answer_synthesis": "standard",
            "structured_comparison": "structured",
            "condensed_summary": "standard",
            "code_aware_answer": "citation",
            # keep canonical strategy names untouched
            "standard": "standard",
            "structured": "structured",
            "citation": "citation",
            "presentation": "presentation",
        }
        generation_strategy = generation_strategy_aliases.get(raw_generation_strategy, "standard")

        return {
            "query_type": self._canonicalize_query_type(str(strategy.get("query_type", "conceptual"))),

            "query_transform": {
                "is_query_clear": is_query_clear,
                "ambiguity_type": ambiguity_type,
                "clarity_transformation": clarity_transformation,
                "type_transformation": type_transformation,
            },

            "retrieval": {
                "retrieval_type": retrieval_type,
                "initial_k": initial_k,
                "query_variants": retrieval.get("query_variants", []),
                "split_k_across_variants": bool(
                    retrieval.get("split_k_across_variants", False)
                ),
            },

            "mmr": {
                "enabled": mmr_enabled,
                "fetch_k": mmr_fetch_k,
                "lambda_mult": mmr_lambda,
            },

            "reranking": {
                "enabled": rerank_enabled,
                "candidate_k": candidate_k,
                "mode": mode,
                "model": model,
            },

            "context": {
                "token_budget_constrained": bool(
                    context.get("token_budget_constrained", False)
                ),
                "compression_enabled": bool(
                    context.get("compression_enabled", False)
                ),
                "long_context_available": bool(
                    context.get("long_context_available", False)
                ),
                "final_k": final_k,
            },

            "generation": {
                "strategy": generation_strategy
            },

            "reason": strategy.get("reason", ""),
            "query_signals": query_signals,
        }
