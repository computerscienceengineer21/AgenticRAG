"""Unit tests for the document ingestion facade."""

from __future__ import annotations

from dataclasses import dataclass
from types import SimpleNamespace

import pytest

from agentic_rag.ingestion.pipelines.document_ingestion import DocumentIngestionPipeline
from packages.shared.types import AgentResult, Chunk


@dataclass
class _FakeInjector:
    orchestrator: object

    def get(self, _cls):
        return self.orchestrator


class _FakeOrchestrator:
    def __init__(self, result: AgentResult) -> None:
        self.result = result
        self.calls = []

    async def execute_ingestion(self, docs, context):
        self.calls.append((docs, context))
        return self.result


@pytest.mark.asyncio
async def test_run_builds_documents_and_summarises_result(monkeypatch):
    orchestrator = _FakeOrchestrator(
        AgentResult(
            success=True,
            data=[Chunk(id="c1", content="chunk", document_id="d1", chunk_index=0)],
            metadata={"pipeline": "ingestion"},
        )
    )
    monkeypatch.setattr(
        "agentic_rag.ingestion.pipelines.document_ingestion.get_injector",
        lambda: _FakeInjector(orchestrator),
    )

    pipeline = DocumentIngestionPipeline()
    result = await pipeline.run(["/tmp/sample-a.pdf", "/tmp/sample-b.pdf"])

    assert result.num_documents == 2
    assert result.num_chunks == 1
    assert result.stats == {"num_pdfs": 2, "num_documents": 2, "num_chunks": 1}
    assert result.metadata == {"pipeline": "ingestion"}

    docs, _ = orchestrator.calls[0]
    assert len(docs) == 2
    assert all(doc.content == "" for doc in docs)
    assert all(doc.source for doc in docs)


@pytest.mark.asyncio
async def test_run_rejects_empty_path_list(monkeypatch):
    monkeypatch.setattr(
        "agentic_rag.ingestion.pipelines.document_ingestion.get_injector",
        lambda: _FakeInjector(SimpleNamespace()),
    )
    pipeline = DocumentIngestionPipeline()

    with pytest.raises(ValueError, match="No document paths provided"):
        await pipeline.run([])


@pytest.mark.asyncio
async def test_run_raises_when_orchestrator_fails(monkeypatch):
    orchestrator = _FakeOrchestrator(
        AgentResult(success=False, data=None, error="boom")
    )
    monkeypatch.setattr(
        "agentic_rag.ingestion.pipelines.document_ingestion.get_injector",
        lambda: _FakeInjector(orchestrator),
    )

    pipeline = DocumentIngestionPipeline()

    with pytest.raises(RuntimeError, match="boom"):
        await pipeline.run(["/tmp/sample.pdf"])
