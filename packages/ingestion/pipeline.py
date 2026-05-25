"""Dynamic agent-driven document ingestion pipeline."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

import structlog

from packages.core.context import ExecutionContext
from packages.core.registry import StrategyRegistry, ToolRegistry
from packages.ingestion.chunking_agent import ChunkingAgent
from packages.ingestion.decisioning import (
    DocumentClassifierEngine,
    IngestionPolicyRouter,
    ParseQualityEvaluator,
    detect_document_features,
)
from packages.ingestion.embedding_agent import EmbeddingAgent
from packages.ingestion.parsing_agent import ParsingAgent
from packages.shared.types import AgentInput, Chunk, Document
from scripts.register_strategies import register_all_strategies

logger = structlog.get_logger(__name__)


# ── Config ────────────────────────────────────────────────────────────────────

@dataclass
class IngestionConfig:
    """
    Configuration for the ingestion pipeline.

    Attributes:
        chunk_size          Characters per chunk
        chunk_overlap       Overlap between consecutive chunks
        device              Inference device for embedding models
        embedding_model     Embedding model (BGE-M3) — used for embeddings
        qdrant_url          Qdrant server URL (use ":memory:" for in-memory mode)
        qdrant_collection   Qdrant collection name
        batch_size          Chunks per embedding batch
        use_in_memory       Use in-memory Qdrant (no server needed)
        faiss_index_path    Where to persist the FAISS index
        batch_size          Chunks per embedding batch
    """
    chunk_size: int = 512
    chunk_overlap: int = 50
    device: str = "cpu"
    embedding_model: str = "BAAI/bge-m3"
    qdrant_url: str = "http://localhost:6333"
    qdrant_collection: str = "documents"
    batch_size: int = 16
    use_in_memory: bool = False
    policy_path: str = "configs/ingestion_dynamic.yaml"
    quality_min_score: float = 0.5
    quality_max_garbled_ratio: float = 0.25


# ── Language Detector ─────────────────────────────────────────────────────────

class LanguageDetector:
    """
    Detects document language for logging and analytics purposes.
    
    Note: With BGE-M3, we use the same embedding model for all languages,
    so this is primarily for observability and metadata.
    """

    @staticmethod
    def detect_language(chunks: List[Chunk]) -> str:
        """
        Simple heuristic: sample the first chunk and check for non-ASCII ratio.
        Returns "english" or "multilingual".
        """
        if not chunks:
            return "english"
        sample = " ".join(c.content for c in chunks[:5])
        non_ascii = sum(1 for ch in sample if ord(ch) > 127)
        ratio = non_ascii / max(len(sample), 1)
        return "multilingual" if ratio > 0.15 else "english"


# ── Vector Store (Qdrant) ────────────────────────────────────────────────────

class QdrantVectorStore:
    """
    Qdrant vector store for storing and retrieving chunk embeddings.
    
    Features:
      - Automatic collection creation with proper configuration
      - Batch insertion for efficiency
      - Metadata storage alongside vectors
      - Cosine similarity search
      - In-memory mode for development (no server needed)
    """

    def __init__(self, url: str, collection_name: str, use_in_memory: bool = False) -> None:
        self.url = url if not use_in_memory else ":memory:"
        self.collection_name = collection_name
        self.use_in_memory = use_in_memory
        self._client = None
        self._chunks: List[Chunk] = []

    def _get_client(self):
        """Lazy initialization of Qdrant client."""
        if self._client is None:
            try:
                from qdrant_client import QdrantClient  # type: ignore
            except ImportError as exc:
                raise ImportError(
                    "qdrant-client is required for vector storage.\n"
                    "Install it with:  pip install qdrant-client"
                ) from exc
            
            if self.use_in_memory:
                logger.info("qdrant_using_in_memory_mode")
                self._client = QdrantClient(":memory:")
            else:
                self._client = QdrantClient(url=self.url)
        return self._client

    def _ensure_collection(self, dim: int) -> None:
        """Create collection if it doesn't exist."""
        from qdrant_client.models import Distance, VectorParams  # type: ignore

        client = self._get_client()
        
        # Check if collection exists
        collections = client.get_collections().collections
        exists = any(c.name == self.collection_name for c in collections)
        
        if not exists:
            client.create_collection(
                collection_name=self.collection_name,
                vectors_config=VectorParams(
                    size=dim,
                    distance=Distance.COSINE,
                ),
            )
            logger.info("qdrant_collection_created", 
                       collection=self.collection_name, 
                       dimension=dim)

    def add(self, chunks: List[Chunk]) -> None:
        """Add embedded chunks to Qdrant."""
        from qdrant_client.models import PointStruct  # type: ignore

        embedded = [c for c in chunks if c.embedding is not None]
        if not embedded:
            return

        dim = len(embedded[0].embedding)
        self._ensure_collection(dim)

        client = self._get_client()
        
        # Prepare points for batch insertion
        points = []
        for idx, chunk in enumerate(embedded):
            point = PointStruct(
                id=len(self._chunks) + idx,
                vector=chunk.embedding,
                payload={
                    "chunk_id": chunk.id,
                    "content": chunk.content,
                    "document_id": chunk.document_id,
                    "chunk_index": chunk.chunk_index,
                    "metadata": chunk.metadata,
                }
            )
            points.append(point)

        # Batch insert
        client.upsert(
            collection_name=self.collection_name,
            points=points,
        )
        
        self._chunks.extend(embedded)
        logger.info("qdrant_chunks_added", 
                   count=len(embedded), 
                   total=len(self._chunks),
                   collection=self.collection_name)

    def search(self, query_vector: List[float], top_k: int = 5) -> List[Chunk]:
        """Search for similar chunks."""
        client = self._get_client()
        
        results = client.search(
            collection_name=self.collection_name,
            query_vector=query_vector,
            limit=top_k,
        )
        
        # Convert results back to Chunk objects
        chunks = []
        for result in results:
            chunk = Chunk(
                id=result.payload["chunk_id"],
                content=result.payload["content"],
                document_id=result.payload["document_id"],
                chunk_index=result.payload["chunk_index"],
                metadata=result.payload["metadata"],
                embedding=result.vector,
            )
            chunks.append(chunk)
        
        return chunks

    @property
    def total_chunks(self) -> int:
        return len(self._chunks)
    
# ── Pipeline Result ───────────────────────────────────────────────────────────

@dataclass
class IngestionResult:
    """Summary of a completed ingestion run."""
    pdf_paths: List[str]
    documents: List[Document]
    chunks: List[Chunk]
    embedded_chunks: List[Chunk]
    detected_language: str
    embedding_model_used: str
    vector_store_url: str
    vector_store_collection: str
    stats: Dict[str, Any] = field(default_factory=dict)


class IngestionPipeline:
    """
    Dynamic ingestion pipeline with classifier/routing/quality/fallback execution.
    Pipeline flow:
        PDFs → Parse → Chunk → Embed (BGE-M3) → Store in Qdrant

    Usage:
        pipeline = IngestionPipeline(config)
        result   = await pipeline.run(["doc1.pdf", "doc2.pdf", "doc3.pdf"])
    """
    def __init__(self, config: Optional[IngestionConfig] = None) -> None:
        self.config = config or IngestionConfig()
        policy_path = Path(self.config.policy_path)
        if not policy_path.exists():
            project_root = Path(__file__).resolve().parents[2]
            candidate = project_root / self.config.policy_path
            if candidate.exists():
                self.config.policy_path = str(candidate)
        self.registry = StrategyRegistry()
        register_all_strategies(self.registry)
        self.tool_registry = ToolRegistry()
        self.parsing_agent = ParsingAgent(self.registry, self.tool_registry)
        self.chunking_agent = ChunkingAgent(self.registry, self.tool_registry)
        self.embedding_agent = EmbeddingAgent(self.registry, self.tool_registry)
        self.classifier = DocumentClassifierEngine()
        self.router = IngestionPolicyRouter(self.config.policy_path)
        self.quality = ParseQualityEvaluator(
            min_score=self.config.quality_min_score,
            max_garbled_ratio=self.config.quality_max_garbled_ratio,
        )
        self.vector_store = QdrantVectorStore(
            url=self.config.qdrant_url,
            collection_name=self.config.qdrant_collection,
            use_in_memory=self.config.use_in_memory
        )
        self.language_detector = LanguageDetector()
      
    def _to_parse_input_docs(self, path: str, metadata: Dict[str, Any]) -> List[Document]:
        return [Document(id=path, content="", source=path, metadata=metadata)]

    async def _parse(self, paths: List[str], ctx: ExecutionContext) -> List[Document]:
        parsed_docs: List[Document] = []
        for path in paths:
            features = detect_document_features(path)
            cls = self.classifier.classify(features)
            routing = self.router.route(features, cls)
            parser_chain = routing.parser_candidates + routing.fallback_chain
            metadata = {
                "detected_extension": features.extension,
                "detected_mime_type": features.mime_type,
                "document_category": cls.category,
                "classification_confidence": cls.confidence,
                "routing_confidence": routing.confidence,
                "routing_parser_chain": parser_chain,
                "routing_chunker_chain": routing.chunker_candidates,
                "require_ocr": routing.require_ocr,
                "table_mode": routing.table_mode,
                "multimodal_mode": routing.multimodal_mode,
            }
            parse_errors: List[str] = []
            parsed: Optional[List[Document]] = None

            for parser_key in parser_chain:
                result = await self.parsing_agent.execute(
                    AgentInput(
                        data=self._to_parse_input_docs(path, metadata),
                        parameters={"strategy": parser_key},
                    ),
                    ctx,
                )
                if not result.success or not result.data:
                    parse_errors.append(f"{parser_key}:{result.error or 'no_output'}")
                    continue

                candidate_docs: List[Document] = result.data
                merged_content = "\n\n".join(d.content for d in candidate_docs if d.content)
                quality = self.quality.evaluate(merged_content, page_count_hint=features.page_count_hint or 1)
                if quality.should_fallback:
                    parse_errors.append(f"{parser_key}:low_quality(score={quality.score:.3f})")
                    continue

                for d in candidate_docs:
                    d.metadata.update(
                        {
                            **metadata,
                            "selected_parser": parser_key,
                            "parse_quality_score": quality.score,
                            "parse_quality": {
                                "text_coverage": quality.text_coverage,
                                "garbled_ratio": quality.garbled_ratio,
                                "heading_quality": quality.heading_quality,
                                "table_signal": quality.table_signal,
                                "empty_ratio": quality.empty_ratio,
                            },
                            "parse_failures": parse_errors,
                        }
                    )
                parsed = candidate_docs
                break

            if parsed is None:
                raise RuntimeError(f"All parsers failed for {path}: {parse_errors}")
            parsed_docs.extend(parsed)
        return parsed_docs
    
    async def _chunk(self, documents: List[Document], ctx: ExecutionContext) -> List[Chunk]:
        all_chunks: List[Chunk] = []
        for doc in documents:
            chain = list(doc.metadata.get("routing_chunker_chain", ["fixed"]))
            errors: List[str] = []
            doc_chunks: Optional[List[Chunk]] = None
            for chunker in chain:
                result = await self.chunking_agent.execute(
                    AgentInput(
                        data=[doc],
                        parameters={
                            "strategy": chunker,
                            "chunk_size": self.config.chunk_size,
                            "overlap": self.config.chunk_overlap,
                        },
                    ),
                    ctx,
                )
                if not result.success or not result.data:
                    errors.append(f"{chunker}:{result.error or 'no_chunks'}")
                    continue
                doc_chunks = result.data
                for c in doc_chunks:
                    c.metadata.update(
                        {
                            "selected_chunking_strategy": chunker,
                            "chunking_failures": errors,
                            "parser_used": doc.metadata.get("selected_parser"),
                            "source_path": doc.source,
                            "document_category": doc.metadata.get("document_category"),
                            "classification_confidence": doc.metadata.get("classification_confidence"),
                        }
                    )
                break
            if doc_chunks is None:
                raise RuntimeError(f"All chunkers failed for doc={doc.id}: {errors}")
            all_chunks.extend(doc_chunks)
        return all_chunks
    
    async def _embed(self, chunks: List[Chunk], ctx: ExecutionContext) -> List[Chunk]:
        """
        Step 3 — Embed chunks using BGE-M3.
        
        BGE-M3 is a multilingual embedding model that works well for all languages,
        so we use it directly without intermediate steps.
        """
        from packages.shared.types import AgentInput

        logger.info("pipeline_step_embed", model=self.config.embedding_model)

        agent_input = AgentInput(
            data=chunks,
            parameters={
                "strategy":   "bge_multilingual",
                "model_name": self.config.embedding_model,
                "device":     self.config.device,
                "batch_size": self.config.batch_size,
            },
        )
        result = await self.embedding_agent.execute(agent_input, ctx)
        if not result.success:
            raise RuntimeError(f"Embedding failed: {result.error}")
        return result.data

    async def _store(self, chunks: List[Chunk]) -> None:
        """Step 4 — Store embeddings in Qdrant."""
        logger.info("pipeline_step_store", 
                   collection=self.config.qdrant_collection,
                   url=self.config.qdrant_url)
        self.vector_store.add(chunks)

   # ── Public entry point ────────────────────────────────────────────────────

    async def run(self, pdf_paths: List[str]) -> IngestionResult:
        """
        Run the full ingestion pipeline on a list of PDF paths.
        Args:
            pdf_paths: List of paths to PDF files

        Returns:
            IngestionResult with all intermediate and final data
        """
        if not pdf_paths:
            raise ValueError("No document paths provided")
        ctx = ExecutionContext()
        logger.info("ingestion_pipeline_started", num_files=len(pdf_paths))
        # 1. Parse
        documents = await self._parse(pdf_paths, ctx)

        # 2. Chunk
        chunks = await self._chunk(documents, ctx)

        # 3. Detect language (for observability)
        language = self.language_detector.detect_language(chunks)
        logger.info("language_detected", language=language)

        # 4. Embed with BGE-M3
        chunks = await self._embed(chunks, ctx)

        # 5. Store in Qdrant
        await self._store(chunks)

        result = IngestionResult(
                pdf_paths=pdf_paths,
                documents=documents,
                chunks=chunks,
                embedded_chunks=[c for c in chunks if c.embedding is not None],
                detected_language=language,
                embedding_model_used=self.config.embedding_model,
                vector_store_url=self.config.qdrant_url,
                vector_store_collection=self.config.qdrant_collection,
                stats={
                    "num_pdfs":      len(pdf_paths),
                    "num_documents": len(documents),
                    "num_chunks":    len(chunks),
                    "embedding_dim": len(chunks[0].embedding) if chunks and chunks[0].embedding else 0,
                },
            )

        logger.info("ingestion_pipeline_complete", **result.stats)
        return result



        


