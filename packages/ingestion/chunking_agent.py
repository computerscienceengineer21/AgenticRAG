"""Chunking agent for document chunking with decision tree orchestration."""

import structlog
from typing import Any, List, Optional, Dict

from packages.core.agents.base import BaseAgent
from packages.core.agents.capability import AgentCapability
from packages.core.context import ExecutionContext
from packages.core.metrics import MetricsCollector
from packages.core.registry import ToolRegistry, StrategyRegistry
from packages.observability.decorators import trace_agent, trace_ingestion
from packages.shared.types import AgentInput, AgentResult, Chunk, Document
from packages.ingestion.utils.document_classifier import DocumentClassifier, DocumentType
from packages.ingestion.utils.entropy_calculator import EntropyCalculator

logger = structlog.get_logger(__name__)


class ChunkingAgent(BaseAgent):
    """
    Agent responsible for intelligent document chunking with decision tree orchestration.
    
    Implements the Agent-Based Financial Document Chunking decision tree:
    
    Decision Flow:
    1. Classify document type (narrative, structured, semi-structured)
    2. Route to appropriate chunking strategy:
       - Narrative: Calculate entropy → Choose strategy (Fixed/Late/Semantic)
       - Structured: Structure-aware chunking
       - Semi-structured: Hierarchical chunking
    3. Add unified metadata layer
    
    Supported chunking strategies:
    - Fixed: Low entropy narrative documents
    - Late Chunking: Medium entropy narrative documents
    - Semantic: High entropy narrative documents
    - Structure-Aware: Structured documents (tables, financial statements)
    - Hierarchical: Semi-structured documents (mixed content)
    
    Tools:
    - classify_document: Classify document type
    - calculate_entropy: Calculate document entropy
    - chunk_fixed: Fixed-size chunking
    - chunk_late: Late chunking with paragraph awareness
    - chunk_semantic: Semantic chunking with embeddings
    - chunk_structure_aware: Structure-aware chunking for tables
    - chunk_hierarchical: Hierarchical parent-child chunking
    """

    def __init__(
        self,
        strategy_registry: StrategyRegistry,
        tool_registry: ToolRegistry,
        metrics_collector: Optional[MetricsCollector] = None,
        use_llm_classifier: bool = False,
    ) -> None:
        """
        Initialize chunking agent.
        
        Args:
            strategy_registry: Registry of chunking strategies
            tool_registry: Tool registry
            metrics_collector: Optional metrics collector
            use_llm_classifier: Whether to use LLM for document classification
        """
        capabilities = [
            AgentCapability(
                name="document_chunking",
                supported_tasks=[
                    "chunk_fixed",
                    "chunk_semantic",
                    "chunk_hierarchical",
                    "chunk_late",
                    "chunk_structure_aware",
                    "classify_document",
                    "calculate_entropy",
                ],
            )
        ]
        
        super().__init__(
            name="ChunkingAgent",
            capabilities=capabilities,
            tool_registry=tool_registry,
            metrics_collector=metrics_collector,
        )
        
        self.strategy_registry = strategy_registry
        
        # Initialize tools
        self.classifier = DocumentClassifier(use_llm=use_llm_classifier)
        self.entropy_calculator = EntropyCalculator()
        
        self.logger.info(
            "chunking_agent_initialized",
            use_llm_classifier=use_llm_classifier,
        )

    @trace_agent()
    async def _execute_internal(
        self,
        input_data: AgentInput,
        context: ExecutionContext,
        tool: Optional[Any],
    ) -> AgentResult:
        """
        Execute chunking with decision tree orchestration.
        
        This method implements the complete decision tree logic:
        1. Classify each document
        2. Route to appropriate strategy based on type and entropy
        3. Add unified metadata
        """
        self.logger.info("chunking_orchestration_started")
        
        documents: List[Document] = input_data.data
        parameters = input_data.parameters
        
        # Check if manual strategy override is provided
        manual_strategy = parameters.get("strategy")
        if manual_strategy:
            return await self._execute_manual_strategy(
                documents, manual_strategy, parameters, context
            )
        
        # Otherwise, use decision tree orchestration
        all_chunks = []
        
        for doc in documents:
            self.logger.info(
                "processing_document",
                document_id=doc.id,
                content_length=len(doc.content),
            )
            
            # Step 1: Classify document type
            doc_type, confidence = self.classifier.classify_with_confidence(doc.content)
            
            self.logger.info(
                "document_classified",
                document_id=doc.id,
                doc_type=doc_type,
                confidence=confidence,
            )
            
            # Step 2: Route to appropriate chunking strategy
            if doc_type == DocumentType.NARRATIVE:
                chunks = await self._process_narrative(doc, parameters, context)
            elif doc_type == DocumentType.STRUCTURED:
                chunks = await self._process_structured(doc, parameters, context)
            else:  # SEMI_STRUCTURED
                chunks = await self._process_semi_structured(doc, parameters, context)
            
            # Step 3: Add document-level metadata
            for chunk in chunks:
                chunk.metadata["document_type"] = doc_type
                chunk.metadata["classification_confidence"] = confidence
            
            all_chunks.extend(chunks)
        
        self.logger.info(
            "chunking_orchestration_completed",
            total_chunks=len(all_chunks),
        )
        
        return AgentResult(
            success=True,
            data=all_chunks,
            metadata={
                "total_chunks": len(all_chunks),
                "num_documents": len(documents),
            },
        )

    async def _process_narrative(
        self,
        doc: Document,
        parameters: Dict[str, Any],
        context: ExecutionContext,
    ) -> List[Chunk]:
        """
        Process narrative documents with entropy-based strategy selection.
        
        Decision logic:
        - Low entropy → Fixed chunking
        - Medium entropy → Late chunking
        - High entropy → Semantic chunking
        """
        # Calculate entropy
        entropy_metrics = self.entropy_calculator.get_entropy_metrics(doc.content)
        entropy_level = entropy_metrics["entropy_level"]
        
        self.logger.info(
            "narrative_entropy_calculated",
            document_id=doc.id,
            entropy_level=entropy_level,
            combined_entropy=entropy_metrics["combined_entropy"],
        )
        
        # Select strategy based on entropy
        if entropy_level == "low":
            strategy_name = "fixed"
            self.logger.info("using_fixed_chunking", document_id=doc.id)
        elif entropy_level == "medium":
            strategy_name = "late_chunking"
            self.logger.info("using_late_chunking", document_id=doc.id)
        else:  # high
            strategy_name = "semantic"
            self.logger.info("using_semantic_chunking", document_id=doc.id)
        
        # Execute strategy
        chunks = await self._execute_strategy(
            strategy_name, [doc], parameters, context
        )
        
        # Add entropy metadata
        for chunk in chunks:
            chunk.metadata.update({
                "processing_branch": "narrative",
                "entropy_level": entropy_level,
                **entropy_metrics,
            })
        
        return chunks

    async def _process_structured(
        self,
        doc: Document,
        parameters: Dict[str, Any],
        context: ExecutionContext,
    ) -> List[Chunk]:
        """
        Process structured documents (tables, financial statements).
        
        Uses structure-aware chunking to preserve table context.
        """
        self.logger.info("using_structure_aware_chunking", document_id=doc.id)
        
        chunks = await self._execute_strategy(
            "structure_aware", [doc], parameters, context
        )
        
        # Add structured metadata
        for chunk in chunks:
            chunk.metadata["processing_branch"] = "structured"
        
        return chunks

    async def _process_semi_structured(
        self,
        doc: Document,
        parameters: Dict[str, Any],
        context: ExecutionContext,
    ) -> List[Chunk]:
        """
        Process semi-structured documents with hierarchical approach.
        
        Uses hierarchical chunking to maintain parent-child relationships.
        """
        self.logger.info("using_hierarchical_chunking", document_id=doc.id)
        
        chunks = await self._execute_strategy(
            "hierarchical", [doc], parameters, context
        )
        
        # Add semi-structured metadata
        for chunk in chunks:
            chunk.metadata["processing_branch"] = "semi_structured"
        
        return chunks

    async def _execute_strategy(
        self,
        strategy_name: str,
        documents: List[Document],
        parameters: Dict[str, Any],
        context: ExecutionContext,
    ) -> List[Chunk]:
        """
        Execute a specific chunking strategy.
        
        Args:
            strategy_name: Name of the strategy to execute
            documents: Documents to chunk
            parameters: Strategy parameters
            context: Execution context
            
        Returns:
            List of chunks
        """
        try:
            strategy_class = self.strategy_registry.get_strategy("chunking", strategy_name)
            strategy = strategy_class(config=parameters)
            chunks = await strategy.execute(documents, context)
            return chunks
        except KeyError:
            self.logger.error(
                "strategy_not_found",
                strategy_name=strategy_name,
            )
            raise ValueError(f"Chunking strategy '{strategy_name}' not found")
        except Exception as e:
            self.logger.error(
                "strategy_execution_failed",
                strategy_name=strategy_name,
                error=str(e),
            )
            raise

    async def _execute_manual_strategy(
        self,
        documents: List[Document],
        strategy_name: str,
        parameters: Dict[str, Any],
        context: ExecutionContext,
    ) -> AgentResult:
        """
        Execute a manually specified strategy (bypass decision tree).
        
        Args:
            documents: Documents to chunk
            strategy_name: Strategy name
            parameters: Strategy parameters
            context: Execution context
            
        Returns:
            AgentResult with chunks
        """
        self.logger.info(
            "manual_strategy_execution",
            strategy=strategy_name,
        )
        
        try:
            chunks = await self._execute_strategy(
                strategy_name, documents, parameters, context
            )
            
            return AgentResult(
                success=True,
                data=chunks,
                metadata={
                    "strategy": strategy_name,
                    "num_chunks": len(chunks),
                    "manual_override": True,
                },
            )
        except Exception as e:
            self.logger.error("manual_strategy_failed", error=str(e))
            return AgentResult(
                success=False,
                data=None,
                error=str(e),
            )

    @trace_ingestion()
    async def chunk(
        self,
        documents: List[Document],
        strategy: Optional[str] = None,
        chunk_size: int = 512,
        context: Optional[ExecutionContext] = None,
    ) -> List[Chunk]:
        """
        Chunk documents using decision tree orchestration or manual strategy.
        
        Args:
            documents: Documents to chunk
            strategy: Optional manual strategy override (bypasses decision tree)
            chunk_size: Size of chunks (for applicable strategies)
            context: Optional execution context
            
        Returns:
            List of chunks
        """
        context = context or ExecutionContext()
        
        input_data = AgentInput(
            data=documents,
            parameters={
                "strategy": strategy,
                "chunk_size": chunk_size,
            },
        )
        
        result = await self.execute(input_data, context)
        
        if not result.success:
            raise RuntimeError(f"Chunking failed: {result.error}")
        
        return result.data
