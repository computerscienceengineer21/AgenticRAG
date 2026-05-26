"""Single-path document ingestion facade using GlobalOrchestrator only."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

from packages.core.context import ExecutionContext
from packages.infrastructure.di_container import get_injector
from packages.orchestration.orchestrator import GlobalOrchestrator
from packages.shared.types import Document


@dataclass
class IngestionConfig:
    """Ingestion options kept for API compatibility with scripts/examples."""

    chunk_size: int = 512
    chunk_overlap: int = 50
    device: str = "cpu"
    embedding_model: str = "BAAI/bge-m3"
    qdrant_url: str = "http://localhost:6333"
    qdrant_collection: str = "documents"
    batch_size: int = 16
    use_in_memory: bool = False


@dataclass
class IngestionResult:
    """Summary for orchestrator-driven ingestion runs."""

    pdf_paths: List[str]
    num_documents: int
    num_chunks: int
    stats: Dict[str, Any] = field(default_factory=dict)
    metadata: Dict[str, Any] = field(default_factory=dict)


class DocumentIngestionPipeline:
    """Thin facade that delegates ingestion to GlobalOrchestrator."""

    def __init__(self, config: Optional[IngestionConfig] = None) -> None:
        self.config = config or IngestionConfig()
        self._orchestrator: GlobalOrchestrator = get_injector().get(GlobalOrchestrator)

    async def run(self, pdf_paths: List[str]) -> IngestionResult:
        if not pdf_paths:
            raise ValueError("No document paths provided")

        docs = [
            Document(id=str(Path(p).resolve()), content="", source=str(Path(p).resolve()), metadata={})
            for p in pdf_paths
        ]
        context = ExecutionContext()
        result = await self._orchestrator.execute_ingestion(docs, context)

        if not result.success:
            raise RuntimeError(result.error or "Ingestion failed")

        data = result.data if isinstance(result.data, list) else []
        num_chunks = len(data)

        return IngestionResult(
            pdf_paths=pdf_paths,
            num_documents=len(docs),
            num_chunks=num_chunks,
            stats={
                "num_pdfs": len(pdf_paths),
                "num_documents": len(docs),
                "num_chunks": num_chunks,
            },
            metadata=result.metadata,
        )
