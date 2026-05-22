"""
Ingestion Pipeline
==================

Implements the full ingestion flow:

    PDF-1, PDF-2, PDF-3
          │
          ▼
       Parsing  (PyPDFParser)
          │
          ▼
    Parsed Documents
          │
          ▼
       Chunking  (FixedChunking)
          │
          ▼
        Chunks
          │
          ▼
    Embedding (BAAI/bge-m3)
          │
          ▼
     Embeddings
          │
          ▼
    Store in Qdrant vector store
"""

import asyncio
import os
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

import structlog

from packages.core.context import ExecutionContext
from packages.core.registry import StrategyRegistry, ToolRegistry
from packages.ingestion.chunking_agent import ChunkingAgent
from packages.ingestion.embedding_agent import EmbeddingAgent
from packages.ingestion.parsing_agent import ParsingAgent
from packages.ingestion.strategies.chunking import FixedChunking
from packages.ingestion.strategies.embedding import BGEMultilingualEmbedding, NomicEmbedding
from packages.ingestion.strategies.parsing import PyPDFParser
from packages.shared.types import Chunk, Document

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
    """
    chunk_size: int = 300
    chunk_overlap: int = 50
    device: str = "cpu"
    embedding_model: str = "BAAI/bge-m3"
    qdrant_url: str = "http://localhost:6333"
    qdrant_collection: str = "documents"
    batch_size: int = 16
    use_in_memory: bool = False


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


# ── Pipeline ──────────────────────────────────────────────────────────────────

class IngestionPipeline:
    """
    Full ingestion pipeline using BGE-M3 embeddings and Qdrant vector store.

    Pipeline flow:
        PDFs → Parse → Chunk → Embed (BGE-M3) → Store in Qdrant

    Usage:
        pipeline = IngestionPipeline(config)
        result   = await pipeline.run(["doc1.pdf", "doc2.pdf", "doc3.pdf"])
    """

    def __init__(self, config: Optional[IngestionConfig] = None) -> None:
        self.config = config or IngestionConfig()
        self._build_agents()
        self.vector_store = QdrantVectorStore(
            url=self.config.qdrant_url,
            collection_name=self.config.qdrant_collection,
            use_in_memory=self.config.use_in_memory
        )
        self.language_detector = LanguageDetector()

    def _build_agents(self) -> None:
        """Wire up agents and register all strategies."""
        registry = StrategyRegistry()
        tool_registry = ToolRegistry()

        # Parsing
        registry.register_strategy("parsing", "pypdf", PyPDFParser)

        # Chunking
        registry.register_strategy("chunking", "fixed", FixedChunking)

        # Embedding — BGE-M3 for all documents
        registry.register_strategy("embedding", "bge_multilingual", BGEMultilingualEmbedding)

        self.parsing_agent   = ParsingAgent(registry, tool_registry)
        self.chunking_agent  = ChunkingAgent(registry, tool_registry)
        self.embedding_agent = EmbeddingAgent(registry, tool_registry)
        self._registry = registry

    # ── Pipeline steps ────────────────────────────────────────────────────────

    async def _parse(self, pdf_paths: List[str], ctx: ExecutionContext) -> List[Document]:
        """Step 1 — Parse all PDFs into Documents."""
        logger.info("pipeline_step_parse", num_files=len(pdf_paths))
        documents: List[Document] = []
        for path in pdf_paths:
            # Create a Document object with the file path
            input_doc = Document(
                id=f"input_{os.path.basename(path)}",
                content="",  # Content will be populated by the parser
                source=path,  # Set source to the file path
                metadata={"path": path, "type": "pdf"}
            )
            docs = await self.parsing_agent.parse(documents=[input_doc], strategy="pypdf", context=ctx)
            documents.extend(docs)
        logger.info("parse_complete", num_documents=len(documents))
        return documents

    async def _chunk(self, documents: List[Document], ctx: ExecutionContext) -> List[Chunk]:
        """Step 2 — Chunk all documents."""
        logger.info("pipeline_step_chunk")
        chunks = await self.chunking_agent.chunk(
            documents=documents,
            strategy="fixed",
            chunk_size=self.config.chunk_size,
            context=ctx,
        )
        logger.info("chunk_complete", num_chunks=len(chunks))
        return chunks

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
