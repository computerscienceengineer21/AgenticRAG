"""
Unit tests for EmbeddingAgent.

These tests cover the agent's own logic using a fake/mock strategy,
so no real API keys or models are needed.
"""

import pytest
from typing import Any, Dict, List
from unittest.mock import MagicMock

from packages.core.context import ExecutionContext
from packages.core.registry import StrategyRegistry, ToolRegistry
from packages.ingestion.embedding_agent import EmbeddingAgent
from packages.ingestion.strategies.embedding import EmbeddingStrategy
from packages.shared.types import AgentInput, Chunk


# ---------------------------------------------------------------------------
# Helpers / Fakes
# ---------------------------------------------------------------------------

def make_chunks(n: int = 3) -> List[Chunk]:
    """Create a list of dummy Chunk objects."""
    return [
        Chunk(
            id=f"chunk-{i}",
            content=f"Sample text for chunk {i}",
            document_id="doc-1",
            chunk_index=i,
        )
        for i in range(n)
    ]


class FakeEmbeddingStrategy(EmbeddingStrategy):
    """
    A minimal in-memory embedding strategy for testing.
    Assigns a fixed-length vector to each chunk without calling any API.
    """

    VECTOR_DIM = 4

    def __init__(self, config: Dict[str, Any]) -> None:
        super().__init__(name="fake", config=config)

    async def execute(
        self,
        input_data: List[Chunk],
        context: ExecutionContext,
    ) -> List[Chunk]:
        for chunk in input_data:
            chunk.embedding = [0.1 * (i + 1) for i in range(self.VECTOR_DIM)]
        return input_data


class FailingEmbeddingStrategy(EmbeddingStrategy):
    """Strategy that always raises an exception — used to test error handling."""

    def __init__(self, config: Dict[str, Any]) -> None:
        super().__init__(name="failing", config=config)

    async def execute(
        self,
        input_data: List[Chunk],
        context: ExecutionContext,
    ) -> List[Chunk]:
        raise RuntimeError("Simulated embedding failure")


def make_agent(extra_strategies: Dict[str, Any] | None = None) -> EmbeddingAgent:
    """
    Build an EmbeddingAgent with a StrategyRegistry pre-loaded with
    FakeEmbeddingStrategy under the name 'fake'.
    """
    registry = StrategyRegistry()
    registry.register_strategy("embedding", "fake", FakeEmbeddingStrategy)
    registry.register_strategy("embedding", "failing", FailingEmbeddingStrategy)

    if extra_strategies:
        for name, cls in extra_strategies.items():
            registry.register_strategy("embedding", name, cls)

    tool_registry = ToolRegistry()
    return EmbeddingAgent(
        strategy_registry=registry,
        tool_registry=tool_registry,
    )


# ---------------------------------------------------------------------------
# Tests: _execute_internal / execute (via AgentInput)
# ---------------------------------------------------------------------------

class TestEmbeddingAgentExecute:

    @pytest.mark.asyncio
    async def test_successful_embedding_returns_success_result(self):
        agent = make_agent()
        chunks = make_chunks(3)
        context = ExecutionContext()

        input_data = AgentInput(data=chunks, parameters={"strategy": "fake"})
        result = await agent.execute(input_data, context)

        assert result.success is True
        assert result.error is None
        assert result.data is not None

    @pytest.mark.asyncio
    async def test_embeddings_are_attached_to_chunks(self):
        agent = make_agent()
        chunks = make_chunks(3)
        context = ExecutionContext()

        input_data = AgentInput(data=chunks, parameters={"strategy": "fake"})
        result = await agent.execute(input_data, context)

        for chunk in result.data:
            assert chunk.embedding is not None
            assert len(chunk.embedding) == FakeEmbeddingStrategy.VECTOR_DIM

    @pytest.mark.asyncio
    async def test_metadata_contains_strategy_and_chunk_count(self):
        agent = make_agent()
        chunks = make_chunks(5)
        context = ExecutionContext()

        input_data = AgentInput(data=chunks, parameters={"strategy": "fake"})
        result = await agent.execute(input_data, context)

        assert result.metadata["strategy"] == "fake"
        assert result.metadata["num_chunks"] == 5

    @pytest.mark.asyncio
    async def test_unknown_strategy_returns_failure_result(self):
        agent = make_agent()
        chunks = make_chunks(2)
        context = ExecutionContext()

        input_data = AgentInput(data=chunks, parameters={"strategy": "nonexistent"})
        result = await agent.execute(input_data, context)

        assert result.success is False
        assert result.data is None
        assert "nonexistent" in result.error

    @pytest.mark.asyncio
    async def test_strategy_execution_error_returns_failure_result(self):
        agent = make_agent()
        chunks = make_chunks(2)
        context = ExecutionContext()

        input_data = AgentInput(data=chunks, parameters={"strategy": "failing"})
        result = await agent.execute(input_data, context)

        assert result.success is False
        assert "Simulated embedding failure" in result.error

    @pytest.mark.asyncio
    async def test_defaults_to_openai_strategy_name_when_no_strategy_param(self):
        """
        When no 'strategy' key is in parameters, the agent defaults to 'openai'.
        Since 'openai' is not registered here, we expect a graceful failure
        (not an unhandled exception).
        """
        agent = make_agent()
        chunks = make_chunks(1)
        context = ExecutionContext()

        input_data = AgentInput(data=chunks, parameters={})  # no strategy key
        result = await agent.execute(input_data, context)

        assert result.success is False
        assert "openai" in result.error

    @pytest.mark.asyncio
    async def test_empty_chunk_list_returns_success_with_empty_data(self):
        agent = make_agent()
        context = ExecutionContext()

        input_data = AgentInput(data=[], parameters={"strategy": "fake"})
        result = await agent.execute(input_data, context)

        assert result.success is True
        assert result.data == []
        assert result.metadata["num_chunks"] == 0


# ---------------------------------------------------------------------------
# Tests: embed() convenience method
# ---------------------------------------------------------------------------

class TestEmbeddingAgentEmbedMethod:

    @pytest.mark.asyncio
    async def test_embed_returns_chunks_with_embeddings(self):
        agent = make_agent()
        chunks = make_chunks(4)

        result_chunks = await agent.embed(chunks, strategy="fake")

        assert len(result_chunks) == 4
        for chunk in result_chunks:
            assert chunk.embedding is not None

    @pytest.mark.asyncio
    async def test_embed_raises_on_failure(self):
        agent = make_agent()
        chunks = make_chunks(2)

        with pytest.raises(RuntimeError, match="Embedding failed"):
            await agent.embed(chunks, strategy="nonexistent")

    @pytest.mark.asyncio
    async def test_embed_uses_provided_context(self):
        agent = make_agent()
        chunks = make_chunks(2)
        ctx = ExecutionContext(user_id="test-user", session_id="session-42")

        # Should complete without error and use the provided context
        result_chunks = await agent.embed(chunks, strategy="fake", context=ctx)
        assert len(result_chunks) == 2

    @pytest.mark.asyncio
    async def test_embed_creates_default_context_when_none_provided(self):
        agent = make_agent()
        chunks = make_chunks(1)

        # No context passed — agent should create one internally
        result_chunks = await agent.embed(chunks, strategy="fake")
        assert len(result_chunks) == 1


# ---------------------------------------------------------------------------
# Tests: Agent capabilities and metadata
# ---------------------------------------------------------------------------

class TestEmbeddingAgentCapabilities:

    def test_agent_name_is_set(self):
        agent = make_agent()
        assert agent.name == "EmbeddingAgent"

    def test_agent_has_embedding_capability(self):
        agent = make_agent()
        caps = agent.get_capabilities()
        assert any(cap.name == "embedding_generation" for cap in caps)

    def test_agent_supports_embed_text_task(self):
        agent = make_agent()
        assert agent.supports_task("embed_text") is True

    def test_agent_supports_embed_batch_task(self):
        agent = make_agent()
        assert agent.supports_task("embed_batch") is True

    def test_agent_does_not_support_unrelated_task(self):
        agent = make_agent()
        assert agent.supports_task("parse_document") is False

    def test_agent_has_unique_id(self):
        agent1 = make_agent()
        agent2 = make_agent()
        assert agent1.agent_id != agent2.agent_id
