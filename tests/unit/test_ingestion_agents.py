"""Unit tests for ingestion pipeline components."""

from __future__ import annotations

from dataclasses import dataclass

import pytest

from packages.core.context import ExecutionContext
from packages.core.registry import StrategyRegistry, ToolRegistry
from packages.ingestion.chunking_agent import ChunkingAgent
from packages.ingestion.parsing_agent import ParsingAgent
from packages.shared.types import AgentInput, Chunk, Document


@dataclass
class _FakeParsingStrategy:
    config: dict

    async def execute(self, source_path, context):
        return [
            Document(
                id=f"parsed:{source_path}",
                content="parsed text",
                source=source_path,
                metadata={"from": "parser"},
            )
        ]


@dataclass
class _FakeChunkingStrategy:
    config: dict

    async def execute(self, documents, context):
        return [
            Chunk(
                id="chunk-1",
                content=documents[0].content,
                document_id=documents[0].id,
                chunk_index=0,
                metadata={"from": "chunker"},
            )
        ]


def _registry_with(strategy_type: str, name: str, cls):
    registry = StrategyRegistry()
    registry.register_strategy(strategy_type, name, cls, override=True)
    return registry


@pytest.mark.asyncio
async def test_parsing_agent_sets_registry_metadata():
    agent = ParsingAgent(
        strategy_registry=_registry_with("parsing", "fake", _FakeParsingStrategy),
        tool_registry=ToolRegistry(),
    )
    result = await agent.execute(
        AgentInput(
            data=[
                Document(
                    id="d1",
                    content="",
                    source="/tmp/doc.pdf",
                    metadata={"corpus_id": "corp-1", "document_id": "d1"},
                )
            ],
            parameters={"strategy": "fake"},
        ),
        ExecutionContext(),
    )

    assert result.success is True
    assert result.metadata["strategy"] == "fake"
    assert result.metadata["num_inputs"] == 1
    parsed = result.data[0]
    assert parsed.id == "d1"
    assert parsed.metadata["corpus_id"] == "corp-1"
    assert parsed.metadata["document_id"] == "d1"
    assert parsed.metadata["from"] == "parser"
    assert parsed.metadata["parser_executor"] == "ParsingAgent"
    assert parsed.metadata["resolved_parser_registry_key"] == "fake"


@pytest.mark.asyncio
async def test_parsing_agent_rejects_missing_strategy():
    agent = ParsingAgent(
        strategy_registry=_registry_with("parsing", "fake", _FakeParsingStrategy),
        tool_registry=ToolRegistry(),
    )
    result = await agent.execute(
        AgentInput(data=[Document(id="d1", content="", source="/tmp/doc.pdf")], parameters={}),
        ExecutionContext(),
    )

    assert result.success is False
    assert "parsing strategy" in result.error.lower()


@pytest.mark.asyncio
async def test_chunking_agent_sets_executor_metadata():
    agent = ChunkingAgent(
        strategy_registry=_registry_with("chunking", "fake", _FakeChunkingStrategy),
        tool_registry=ToolRegistry(),
    )
    result = await agent.execute(
        AgentInput(
            data=[Document(id="d1", content="hello", source="/tmp/doc.pdf")],
            parameters={"strategy": "fake"},
        ),
        ExecutionContext(),
    )

    assert result.success is True
    assert result.metadata["num_chunks"] == 1
    chunk = result.data[0]
    assert chunk.metadata["chunker_executor"] == "ChunkingAgent"
    assert chunk.metadata["resolved_chunker_registry_key"] == "fake"


@pytest.mark.asyncio
async def test_chunking_agent_rejects_non_documents():
    agent = ChunkingAgent(
        strategy_registry=_registry_with("chunking", "fake", _FakeChunkingStrategy),
        tool_registry=ToolRegistry(),
    )
    result = await agent.execute(
        AgentInput(data=["not-a-document"], parameters={"strategy": "fake"}),
        ExecutionContext(),
    )

    assert result.success is False
    assert "list[document]" in result.error.lower()
