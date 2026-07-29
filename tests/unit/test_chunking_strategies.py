from __future__ import annotations

from types import SimpleNamespace

import pytest

from packages.core.context import ExecutionContext
from packages.ingestion.strategies.chunking import HierarchicalChunking
from packages.ingestion.strategies import chunking as chunking_module
from packages.shared.types import Document


class _FakeHierarchicalParser:
    def __init__(self) -> None:
        self.seen_documents = None

    def get_nodes_from_documents(self, documents):
        self.seen_documents = documents
        return [
            SimpleNamespace(
                node_id="node-1",
                text="chunk text",
                metadata={"parser_key": "parser_value"},
                relationships={},
                parent_node=None,
            )
        ]


@pytest.mark.asyncio
async def test_hierarchical_chunking_keeps_large_metadata_off_parser_input(monkeypatch):
    fake_parser = _FakeHierarchicalParser()

    monkeypatch.setattr(
        chunking_module,
        "HierarchicalNodeParser",
        SimpleNamespace(from_defaults=lambda **kwargs: fake_parser),
    )
    monkeypatch.setattr(chunking_module, "get_leaf_nodes", lambda nodes: nodes)

    strategy = HierarchicalChunking(config={})
    document = Document(
        id="doc-1",
        content="hello world",
        metadata={
            "filename": "paper.pdf",
            "corpus_id": "corp-1",
            "document_id": "doc-1",
            "long_metadata": "x" * 300,
        },
    )

    chunks = await strategy.execute([document], ExecutionContext())

    assert fake_parser.seen_documents is not None
    assert fake_parser.seen_documents[0].metadata == {}
    assert len(chunks) == 1
    assert chunks[0].metadata["filename"] == "paper.pdf"
    assert chunks[0].metadata["long_metadata"] == "x" * 300
    assert chunks[0].metadata["parser_key"] == "parser_value"
    assert chunks[0].metadata["chunk_strategy"] == "hierarchical"
    assert chunks[0].metadata["should_index"] is True
