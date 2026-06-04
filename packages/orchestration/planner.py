"""Planner agent for building execution plans."""

from pathlib import Path
import structlog
from typing import Any, List, Optional
import json
import os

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
from packages.orchestration.workflow_context import WorkflowContext
from packages.retrieval.query_transform.decision_tree_executor import (
    QueryTransformDecisionTreeExecutor,
)
from packages.shared.config import get_settings
from packages.shared.types import AgentInput, AgentResult, Document, Query

logger = structlog.get_logger(__name__)


from langchain_community.llms import Ollama

llm = Ollama(
    model=os.getenv("OLLAMA_MODEL", "gemma4:31b-cloud"),
    base_url=os.getenv("OLLAMA_BASE_URL", "http://localhost:11434"),
    temperature=0.0,
)


RETRIEVAL_DECISION_TREE = """
QUERY TRANSFORM RULES

1. Query clarity check:
- If query is clear → keep original query, proceed to query type transformation
- If query is unclear → check ambiguity type

2. Ambiguity handling:
- If too broad → apply narrow_scope transformation
- If multiple meanings → generate query_variants

3. Query transformation by query type (apply after clarity/ambiguity handling):
- Factoid → keyword_expansion
- Conceptual → semantic_rewrite
- Multi-hop → sub_query_decomposition
- Comparison → comparison_query_generation
- Summarization → summary_focused_rewrite
- Code docs → technical_entity_extraction

RETRIEVAL RULES

1. Choose retrieval type according to query type:
- Factoid → sparse retrieval
- Conceptual → dense retrieval
- Multi-hop → hybrid retrieval
- Comparison → hybrid retrieval
- Summarization → dense retrieval
- Code docs → hybrid retrieval

2. Choose base initial_k according to query type:
- Factoid → 5 to 10
- Conceptual → 10 to 20
- Multi-hop → 30 to 50
- Comparison → 20 to 40
- Summarization → 20 to 50
- Code docs → 10 to 20

3. Ambiguity handling:
- If ambiguity detected:
  increase initial_k by 10 to 20
  use exploratory retrieval

4. Multi-hop handling:
- If multi-hop reasoning needed:
  increase initial_k to 50 to 100

5. Query variant handling:
- If query variants exist:
  split K equally across variants
  aggregate retrieved results

6. Hybrid retrieval:
- If hybrid retrieval enabled:
  combine BM25 + dense retrieval
  increase initial_k by 20 to 30 percent

MMR RULES

1. Use MMR before reranking when:
- query type is conceptual
- query type is multi-hop
- query type is comparison
- query type is summarization

2. MMR settings:
- fetch_k = initial_k
- lambda = 0.5 to 0.8
- preserve chunk diversity

RERANKING RULES

1. Skip reranking when:
- fewer than 5 documents
- dense retrieval confidence > 0.88

2. Use reranking when:
- query type is multi-hop
- query type is comparison
- query type is analytical
- query type is code docs
- retrieval is sparse
- retrieval is hybrid

3. Candidate pool rules:
- candidate_k = initial_k
- if candidate pool >= 50:
  consider cascading reranking

4. Cascading reranking:
- first-stage reranker:
  MiniLM or BGE-base
- rerank top 20 to 50 docs
- then apply stronger reranker

RERANKER MODEL RULES

1. Low latency:
- cross-encoder/ms-marco-MiniLM-L-6-v2

2. Balanced accuracy:
- bge-reranker-base

3. High accuracy:
- bge-reranker-large

4. Multilingual:
- bge-reranker-v2-m3

5. Code docs:
- code-aware reranker


FINAL K RULES

1. Compute final_k using:
- rerank results

2. Minimum final_k:
- never below 3 to 5

GENERATION RULES

1. Factoid:
- concise grounded answer

2. Conceptual:
- explanatory answer

3. Multi-hop:
- reasoned synthesis

4. Comparison:
- structured comparison

5. Summarization:
- condensed summary

6. Code docs:
- code-aware answer

7. If context insufficient:
- return partial answer
- or explicitly say insufficient context
"""


def _extract_json_object(text: str) -> str:
    import re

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
        self.classifier = DocumentClassifierEngine()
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
            query_text="What is the difference between savings and current account?",
            query_type="Comparison",
        )

        # Validate query transform decisions
        qt_decisions = strategy["query_transform"]
        if not self.qt_decision_executor.validate_decisions(qt_decisions):
            self.logger.warning(
                "query_transform_decisions_invalid",
                decisions=qt_decisions,
                message="LLM decisions are inconsistent with flowchart rules"
            )

        # Build query transform tool configuration from decisions
        qt_tool_config = self.qt_decision_executor.build_tool_config(qt_decisions)

        # Step 1: Query transformation
        query_transform_step = plan.add_step(
            agent_name="QueryTransformAgent",
            input_data={"query": query.text},
            parameters={
                "query_type": strategy["query_type"],
                "is_query_clear": qt_decisions["is_query_clear"],
                "ambiguity_type": qt_decisions["ambiguity_type"],
                "clarity_transformation": qt_decisions["clarity_transformation"],
                "type_transformation": qt_decisions["type_transformation"],
                "tool_config": qt_tool_config.model_dump(),  # Pass tool configuration
                "query_variants": strategy["retrieval"]["query_variants"],
                "split_k_across_variants": strategy["retrieval"]["split_k_across_variants"],
            },
        )

        # Step 2: Retrieval
        retrieval_step = plan.add_step(
            agent_name="RetrievalAgent",
            input_data={"query": query.text},
            dependencies=[query_transform_step.step_id],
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

        # Step 4: Generation
        plan.add_step(
            agent_name="GenerationAgent",
            input_data={"query": query.text},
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
        if cls.category == "financial_report" and "structure_aware" in chunker_chain:
            selected_chunker = "structure_aware"

        # Optional hybrid evaluation loop:
        # LLM performs final document classification using heuristic signals,
        # and can also propose parser/chunker; planner validates against candidates.
        if evaluation_mode == "hybrid":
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

        self.logger.info(
            "ingestion_execution_plan_created",
            source_path=str(source_path),
            evaluation_mode=evaluation_mode,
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
            span.set_attribute(SpanAttributes.INGESTION_DOCUMENT_CATEGORY, cls.category)
            span.set_attribute(SpanAttributes.INGESTION_CLASSIFICATION_CONFIDENCE, float(cls.confidence))
            span.set_attribute(SpanAttributes.INGESTION_PARSER_STRATEGY, selected_parser)
            span.set_attribute(SpanAttributes.INGESTION_CHUNKING_STRATEGY, selected_chunker)
            self._set_span_attr_json(SpanAttributes.INGESTION_PLANNER_SIGNALS, signals)
            self._set_span_attr_json(SpanAttributes.INGESTION_LLM_DECISION, llm_decision or {})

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
        
        es_settings = get_settings().elasticsearch

        # Step 3: Persist chunk text to Elasticsearch (BM25; parallel to embedding)
        plan.add_step(
            agent_name="SparseIndexAgent",
            input_data={},
            dependencies=[chunk_step.step_id],
            parameters={
                "elasticsearch_url": es_settings.url,
                "elasticsearch_index": es_settings.index_name,
            },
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
        
        print("FUNCTION STARTED")


        prompt = f"""
    You are a RAG retrieval strategy planner.

    You will receive:
    1. User query
    2. Query type
    3. Decision tree

    Your job:
    Generate ONE retrieval strategy JSON according to the decision tree.

    User query:
    {query_text}

    Query type:
    {query_type}

    Decision tree:
    {RETRIEVAL_DECISION_TREE}

    Return ONLY valid JSON with this schema:

    {{
    "query_type": "{query_type}",
    "query_transform": {{
        "is_query_clear": true,
        "ambiguity_type": "none | too_broad | multiple_meanings",
        "clarity_transformation": "none | narrow_scope | generate_variants",
        "type_transformation": "keyword_expansion | semantic_rewrite | sub_query_decomposition | comparison_query_generation | summary_focused_rewrite | technical_entity_extraction"
    }},
    "retrieval": {{
        "retrieval_type": "sparse | dense | hybrid",
        "initial_k": 10,
        "query_variants": [],
        "split_k_across_variants": false
    }},
    "mmr": {{
        "enabled": true,
        "fetch_k": 10,
        "lambda_mult": 0.7
    }},
    "reranking": {{
        "enabled": true,
        "candidate_k": 10,
        "mode": "single | cascading | none",
        "model": "cross-encoder/ms-marco-MiniLM-L-6-v2 | bge-reranker-base | bge-reranker-large | bge-reranker-v2-m3 | code_aware | none"
    }},
    "context": {{
        "token_budget_constrained": false,
        "compression_enabled": false,
        "long_context_available": false,
        "final_k": 10
    }},
    "generation": {{
        "strategy": "concise_grounded_answer | clear_explanatory_answer | reasoned_answer_synthesis | structured_comparison | condensed_summary | code_aware_answer"
    }},
    "reason": "short reason"
    }}
    """
        
        print("CALLING LLM")

        response = llm.invoke(prompt)

        print("RAW LLM RESPONSE:")
        print(repr(response))

        llm_response = getattr(response, "content", None)
        if not isinstance(llm_response, str) or not llm_response.strip():
            llm_response = str(response)

        if not llm_response or not llm_response.strip():
            logger.warning("planner_llm_empty_response", query_text=query_text, query_type=query_type)
            return self.validate_strategy(self._fallback_strategy(query_type=query_type))

        json_str = _extract_json_object(llm_response)

        # Remove JSON comments (// style)
        import re

        json_str = re.sub(r"//.*", "", json_str)

        try:
            strategy = json.loads(json_str)
        except json.JSONDecodeError:
            logger.warning(
                "planner_llm_json_parse_failed",
                query_text=query_text,
                query_type=query_type,
                response_preview=llm_response[:200],
            )
            return self.validate_strategy(self._fallback_strategy(query_type=query_type))

        return self.validate_strategy(strategy)

    def _fallback_strategy(self, *, query_type: str) -> dict:
        qtype = (query_type or "").strip().lower()
        if qtype in {"comparison", "compare"}:
            retrieval_type = "hybrid"
            initial_k = 20
            generation = "structured_comparison"
            type_transformation = "comparison_query_generation"
        elif qtype in {"multi-hop", "multihop"}:
            retrieval_type = "hybrid"
            initial_k = 40
            generation = "reasoned_answer_synthesis"
            type_transformation = "sub_query_decomposition"
        elif qtype in {"summarization", "summary"}:
            retrieval_type = "dense"
            initial_k = 30
            generation = "condensed_summary"
            type_transformation = "summary_focused_rewrite"
        elif qtype in {"factoid", "factual"}:
            retrieval_type = "sparse"
            initial_k = 10
            generation = "concise_grounded_answer"
            type_transformation = "keyword_expansion"
        else:
            retrieval_type = "hybrid"
            initial_k = 20
            generation = "clear_explanatory_answer"
            type_transformation = "semantic_rewrite"

        return {
            "query_type": query_type,
            "query_transform": {
                "is_query_clear": True,
                "ambiguity_type": "none",
                "clarity_transformation": "none",
                "type_transformation": type_transformation,
            },
            "retrieval": {
                "retrieval_type": retrieval_type,
                "initial_k": initial_k,
                "query_variants": [],
                "split_k_across_variants": False,
            },
            "mmr": {
                "enabled": retrieval_type != "sparse",
                "fetch_k": initial_k,
                "lambda_mult": 0.7,
            },
            "reranking": {
                "enabled": retrieval_type != "sparse",
                "candidate_k": initial_k,
                "mode": "single",
                "model": "bge-reranker-base",
            },
            "context": {
                "token_budget_constrained": False,
                "compression_enabled": False,
                "long_context_available": False,
                "final_k": max(5, min(initial_k, 20)),
            },
            "generation": {
                "strategy": generation,
            },
            "reason": "Fallback strategy used because Ollama returned empty or non-JSON output.",
        }
    
    
    def validate_strategy(self, strategy: dict) -> dict:
        query_transform = strategy.get("query_transform", {})
        retrieval = strategy.get("retrieval", {})
        mmr = strategy.get("mmr", {})
        reranking = strategy.get("reranking", {})
        context = strategy.get("context", {})
        generation = strategy.get("generation", {})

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
            allowed_models = [
                "cross-encoder/ms-marco-MiniLM-L-6-v2",
                "bge-reranker-base",
                "bge-reranker-large",
                "bge-reranker-v2-m3",
                "code_aware",
            ]
            if model not in allowed_models:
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
        }
        generation_strategy = generation_strategy_aliases.get(raw_generation_strategy, "standard")

        return {
            "query_type": strategy.get("query_type"),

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
        }
