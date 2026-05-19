"""
Ingestion Pipeline
==================

Implements the full ingestion flow from the diagram:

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
    Model Selection
     ┌────┴────┐
  English   (Multilingual — skipped per requirements)
     │
   NOMIC  ──generalise──►  BAAI/bge-m3  (BGEMultilingualEmbedding)
                                │
                                ▼
                           Embeddings
                                │
                                ▼
                     Store in FAISS vector index
                     (PCA / multilingual branch skipped)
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
        intermediate_model  English-path model (Nomic) — used for selection step
        final_model         Converging model (BGE-M3) — used for final embeddings
        faiss_index_path    Where to persist the FAISS index
        batch_size          Chunks per embedding batch
    """
    chunk_size: int = 300
    chunk_overlap: int = 50
    device: str = "cpu"
    intermediate_model: str = "nomic-ai/nomic-embed-text-v1.5"
    final_model: str = "BAAI/bge-m3"
    faiss_index_path: str = "faiss_index"
    batch_size: int = 16


# ── Model Selector ────────────────────────────────────────────────────────────

class ModelSelector:
    """
    Decides which embedding strategy to use based on document language.

    From the diagram:
      English documents  →  Nomic  →  generalise  →  BGE-multilingual
      Multilingual docs  →  (skipped per requirements)  →  BGE-multilingual

    In both cases the FINAL embedding model is BGEMultilingualEmbedding (bge-m3).
    The intermediate Nomic step is the "E Model selection" node — it acts as a
    quality gate / generalisation step before handing off to bge-m3.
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

    @staticmethod
    def select_intermediate_strategy(language: str, config: IngestionConfig) -> str:
        """
        Returns the strategy name for the intermediate (selection) step.
        English → nomic.  Multilingual branch is skipped per requirements.
        """
        # Both paths converge to bge_multilingual; for English we run Nomic first.
        return "nomic" if language == "english" else "bge_multilingual"


# ── Vector Store (FAISS) ──────────────────────────────────────────────────────

class FAISSVectorStore:
    """
    Lightweight FAISS wrapper for storing and persisting chunk embeddings.

    Stores:
      - The FAISS flat-IP index (inner-product on unit vectors = cosine sim)
      - A parallel list of Chunk objects for metadata retrieval
    """

    def __init__(self, index_path: str) -> None:
        self.index_path = index_path
        self._index = None
        self._chunks: List[Chunk] = []

    def _get_or_create_index(self, dim: int):
        try:
            import faiss  # type: ignore
        except ImportError as exc:
            raise ImportError(
                "faiss-cpu is required for vector storage.\n"
                "Install it with:  pip install faiss-cpu"
            ) from exc

        if self._index is None:
            self._index = faiss.IndexFlatIP(dim)  # inner product on unit vectors
        return self._index

    def add(self, chunks: List[Chunk]) -> None:
        """Add embedded chunks to the index."""
        import numpy as np

        embedded = [c for c in chunks if c.embedding is not None]
        if not embedded:
            return

        dim = len(embedded[0].embedding)
        index = self._get_or_create_index(dim)

        vectors = np.array([c.embedding for c in embedded], dtype="float32")
        index.add(vectors)
        self._chunks.extend(embedded)

        logger.info("faiss_chunks_added", count=len(embedded), total=len(self._chunks))

    def save(self) -> None:
        """Persist the index and chunk metadata to disk."""
        import pickle
        import faiss  # type: ignore

        os.makedirs(self.index_path, exist_ok=True)
        faiss.write_index(self._index, os.path.join(self.index_path, "index.faiss"))

        with open(os.path.join(self.index_path, "chunks.pkl"), "wb") as f:
            pickle.dump(self._chunks, f)

        logger.info("faiss_index_saved", path=self.index_path, total=len(self._chunks))

    def load(self) -> None:
        """Load a previously saved index from disk."""
        import pickle
        import faiss  # type: ignore

        self._index = faiss.read_index(os.path.join(self.index_path, "index.faiss"))
        with open(os.path.join(self.index_path, "chunks.pkl"), "rb") as f:
            self._chunks = pickle.load(f)

        logger.info("faiss_index_loaded", path=self.index_path, total=len(self._chunks))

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
    intermediate_model_used: str
    final_model_used: str
    vector_store_path: str
    stats: Dict[str, Any] = field(default_factory=dict)


# ── Pipeline ──────────────────────────────────────────────────────────────────

class IngestionPipeline:
    """
    Full ingestion pipeline matching the diagram:

        PDFs → Parse → Chunk → Model Selection → Embed (Nomic) →
        Generalise → Embed (BGE-M3) → Store in FAISS

    Usage:
        pipeline = IngestionPipeline(config)
        result   = await pipeline.run(["doc1.pdf", "doc2.pdf", "doc3.pdf"])
    """

    def __init__(self, config: Optional[IngestionConfig] = None) -> None:
        self.config = config or IngestionConfig()
        self._build_agents()
        self.vector_store = FAISSVectorStore(self.config.faiss_index_path)
        self.model_selector = ModelSelector()

    def _build_agents(self) -> None:
        """Wire up agents and register all strategies."""
        registry = StrategyRegistry()
        tool_registry = ToolRegistry()

        # Parsing
        registry.register_strategy("parsing", "pypdf", PyPDFParser)

        # Chunking
        registry.register_strategy("chunking", "fixed", FixedChunking)

        # Embedding — both models registered
        registry.register_strategy("embedding", "nomic",            NomicEmbedding)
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
            docs = await self.parsing_agent.parse(documents=path, strategy="pypdf", context=ctx)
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

    async def _embed_intermediate(
        self, chunks: List[Chunk], strategy: str, ctx: ExecutionContext
    ) -> List[Chunk]:
        """
        Step 3a — Intermediate embedding (Model Selection node in diagram).
        For English docs this runs Nomic as the selection/generalisation step.
        """
        from packages.shared.types import AgentInput

        model_name = (
            self.config.intermediate_model if strategy == "nomic"
            else self.config.final_model
        )
        logger.info("pipeline_step_intermediate_embed", strategy=strategy, model=model_name)

        agent_input = AgentInput(
            data=chunks,
            parameters={
                "strategy":   strategy,
                "model_name": model_name,
                "device":     self.config.device,
                "batch_size": self.config.batch_size,
            },
        )
        result = await self.embedding_agent.execute(agent_input, ctx)
        if not result.success:
            raise RuntimeError(f"Intermediate embedding failed: {result.error}")
        return result.data

    async def _embed_final(self, chunks: List[Chunk], ctx: ExecutionContext) -> List[Chunk]:
        """
        Step 3b — Final embedding with BGE-M3 (converging node in diagram).
        Overwrites the intermediate embeddings with the final production vectors.
        """
        from packages.shared.types import AgentInput

        logger.info("pipeline_step_final_embed", model=self.config.final_model)

        agent_input = AgentInput(
            data=chunks,
            parameters={
                "strategy":   "bge_multilingual",
                "model_name": self.config.final_model,
                "device":     self.config.device,
                "batch_size": self.config.batch_size,
            },
        )
        result = await self.embedding_agent.execute(agent_input, ctx)
        if not result.success:
            raise RuntimeError(f"Final embedding failed: {result.error}")
        return result.data

    async def _store(self, chunks: List[Chunk]) -> None:
        """Step 4 — Store embeddings in FAISS."""
        logger.info("pipeline_step_store")
        self.vector_store.add(chunks)
        self.vector_store.save()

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

        # 3. Model selection — detect language
        language = self.model_selector.detect_language(chunks)
        intermediate_strategy = self.model_selector.select_intermediate_strategy(
            language, self.config
        )
        logger.info("model_selection", detected_language=language,
                    intermediate_strategy=intermediate_strategy)

        # 3a. Intermediate embedding (Nomic for English)
        chunks = await self._embed_intermediate(chunks, intermediate_strategy, ctx)

        # 3b. Final embedding — BGE-M3 (converging node)
        chunks = await self._embed_final(chunks, ctx)

        # 4. Store in FAISS
        await self._store(chunks)

        result = IngestionResult(
            pdf_paths=pdf_paths,
            documents=documents,
            chunks=chunks,
            embedded_chunks=[c for c in chunks if c.embedding is not None],
            detected_language=language,
            intermediate_model_used=self.config.intermediate_model,
            final_model_used=self.config.final_model,
            vector_store_path=self.config.faiss_index_path,
            stats={
                "num_pdfs":      len(pdf_paths),
                "num_documents": len(documents),
                "num_chunks":    len(chunks),
                "embedding_dim": len(chunks[0].embedding) if chunks and chunks[0].embedding else 0,
            },
        )

        logger.info("ingestion_pipeline_complete", **result.stats)
        return result
