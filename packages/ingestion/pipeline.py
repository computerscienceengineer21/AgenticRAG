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


class FAISSVectorStore:
    """Minimal FAISS wrapper kept for backward compatibility with existing scripts."""

    def __init__(self, index_path: str) -> None:
        self.index_path = index_path
        self._index = None
        self._chunks: List[Chunk] = []

    def _get_or_create_index(self, dim: int):
        import faiss  # type: ignore

        if self._index is None:
            self._index = faiss.IndexFlatIP(dim)
        return self._index

    def add(self, chunks: List[Chunk]) -> None:
        import numpy as np

        embedded = [c for c in chunks if c.embedding is not None]
        if not embedded:
            return
        dim = len(embedded[0].embedding)
        index = self._get_or_create_index(dim)
        vectors = np.array([c.embedding for c in embedded], dtype="float32")
        index.add(vectors)
        self._chunks.extend(embedded)

    def save(self) -> None:
        import faiss  # type: ignore
        import pickle

        if self._index is None:
            return
        os.makedirs(self.index_path, exist_ok=True)
        faiss.write_index(self._index, os.path.join(self.index_path, "index.faiss"))
        with open(os.path.join(self.index_path, "chunks.pkl"), "wb") as f:
            pickle.dump(self._chunks, f)

    @property
    def total_chunks(self) -> int:
        return len(self._chunks)


@dataclass
class IngestionConfig:
    chunk_size: int = 512
    chunk_overlap: int = 50
    device: str = "cpu"
    intermediate_model: str = "nomic-ai/nomic-embed-text-v1.5"
    final_model: str = "BAAI/bge-m3"
    faiss_index_path: str = "faiss_index"
    batch_size: int = 16
    policy_path: str = "configs/ingestion_dynamic.yaml"
    quality_min_score: float = 0.5
    quality_max_garbled_ratio: float = 0.25
    enable_embeddings: bool = True
    persist_index: bool = False


@dataclass
class IngestionResult:
    pdf_paths: List[str]
    documents: List[Document]
    chunks: List[Chunk]
    embedded_chunks: List[Chunk]
    detected_language: str
    intermediate_model_used: str
    final_model_used: str
    vector_store_path: str
    stats: Dict[str, Any] = field(default_factory=dict)


class IngestionPipeline:
    """Dynamic ingestion pipeline with classifier/routing/quality/fallback execution."""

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
        self.vector_store = FAISSVectorStore(self.config.faiss_index_path)

    def _detect_language(self, chunks: List[Chunk]) -> str:
        sample = " ".join(c.content for c in chunks[:5])
        if not sample:
            return "english"
        non_ascii = sum(1 for c in sample if ord(c) > 127)
        ratio = non_ascii / max(len(sample), 1)
        return "multilingual" if ratio > 0.15 else "english"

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

    async def _embed_intermediate(self, chunks: List[Chunk], strategy: str, ctx: ExecutionContext) -> List[Chunk]:
        result = await self.embedding_agent.execute(
            AgentInput(
                data=chunks,
                parameters={
                    "strategy": strategy,
                    "model_name": self.config.intermediate_model if strategy == "nomic" else self.config.final_model,
                    "device": self.config.device,
                    "batch_size": self.config.batch_size,
                },
            ),
            ctx,
        )
        if not result.success:
            raise RuntimeError(f"Intermediate embedding failed: {result.error}")
        return result.data

    async def _embed_final(self, chunks: List[Chunk], ctx: ExecutionContext) -> List[Chunk]:
        result = await self.embedding_agent.execute(
            AgentInput(
                data=chunks,
                parameters={
                    "strategy": "bge_multilingual",
                    "model_name": self.config.final_model,
                    "device": self.config.device,
                    "batch_size": self.config.batch_size,
                },
            ),
            ctx,
        )
        if not result.success:
            raise RuntimeError(f"Final embedding failed: {result.error}")
        return result.data

    async def run(self, pdf_paths: List[str]) -> IngestionResult:
        if not pdf_paths:
            raise ValueError("No document paths provided")
        ctx = ExecutionContext()
        logger.info("dynamic_ingestion_started", num_documents=len(pdf_paths))
        documents = await self._parse(pdf_paths, ctx)
        chunks = await self._chunk(documents, ctx)
        language = self._detect_language(chunks)

        if self.config.enable_embeddings:
            inter = "nomic" if language == "english" else "bge_multilingual"
            chunks = await self._embed_intermediate(chunks, inter, ctx)
            chunks = await self._embed_final(chunks, ctx)

        if self.config.persist_index:
            self.vector_store.add(chunks)
            self.vector_store.save()

        embedded = [c for c in chunks if c.embedding is not None]
        stats = {
            "num_pdfs": len(pdf_paths),
            "num_documents": len(documents),
            "num_chunks": len(chunks),
            "embedded_chunks": len(embedded),
            "embedding_dim": len(embedded[0].embedding) if embedded else 0,
            "ocr_required_docs": len([d for d in documents if d.metadata.get("require_ocr")]),
            "parser_fallback_docs": len([d for d in documents if d.metadata.get("parse_failures")]),
        }
        logger.info("dynamic_ingestion_completed", **stats)
        return IngestionResult(
            pdf_paths=[str(Path(p)) for p in pdf_paths],
            documents=documents,
            chunks=chunks,
            embedded_chunks=embedded,
            detected_language=language,
            intermediate_model_used=self.config.intermediate_model,
            final_model_used=self.config.final_model,
            vector_store_path=self.config.faiss_index_path,
            stats=stats,
        )
