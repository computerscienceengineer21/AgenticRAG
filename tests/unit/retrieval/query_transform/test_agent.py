"""
Unit tests for QueryTransformAgent.

Tests the full agent execution path with a mocked planner,
verifying output assembly, metric emission, and error handling.
"""

from __future__ import annotations

import json
from unittest.mock import AsyncMock, MagicMock, patch
from uuid import uuid4

import pytest

from packages.core.context import ExecutionContext
from packages.core.metrics import InMemoryMetricsCollector
from packages.core.registry import ToolRegistry
from packages.retrieval.query_transform.agent import QueryTransformAgent, _dedup
from packages.retrieval.query_transform.schemas import (
    AnswerType,
    LLMProviderConfig,
    QueryTransformConfig,
    QueryTransformInput,
    QueryTransformOutput,
    QueryTransformState,
    RetrievalIntent,
    RetrievalStrategy,
    RetrieverHints,
    TemporalConstraint,
    ToolExecutionConfig,
    ToolResult,
)
from packages.shared.types import AgentInput


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_agent(
    tool_results: list[ToolResult] | None = None,
    config: QueryTransformConfig | None = None,
) -> tuple[QueryTransformAgent, InMemoryMetricsCollector]:
    """Build an agent with a mocked planner."""
    if config is None:
        config = QueryTransformConfig(tools=[], llm=LLMProviderConfig(provider="mock", model="mock-model"))

    mock_planner = MagicMock()
    mock_planner.execute = AsyncMock(return_value=tool_results or [])

    metrics = InMemoryMetricsCollector()
    agent = QueryTransformAgent(
        planner=mock_planner,
        config=config,
        tool_registry=ToolRegistry(),
        metrics_collector=metrics,
    )
    return agent, metrics


def _make_input(query: str = "What is RAG?") -> QueryTransformInput:
    return QueryTransformInput(user_query=query)


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


class TestQueryTransformAgent:
    @pytest.mark.asyncio
    async def test_transform_returns_output(self) -> None:
        agent, _ = _make_agent(tool_results=[ToolResult(tool_name="t", success=True)])
        output = await agent.transform(_make_input())

        assert isinstance(output, QueryTransformOutput)
        assert output.normalized_query == "What is RAG?"

    @pytest.mark.asyncio
    async def test_output_contains_request_id(self) -> None:
        agent, _ = _make_agent()
        inp = _make_input()
        output = await agent.transform(inp)
        assert output.request_id == inp.request_id

    @pytest.mark.asyncio
    async def test_confidence_score_reflects_tool_success_rate(self) -> None:
        results = [
            ToolResult(tool_name="a", success=True),
            ToolResult(tool_name="b", success=True),
            ToolResult(tool_name="c", success=False),
        ]
        agent, _ = _make_agent(tool_results=results)
        output = await agent.transform(_make_input())
        # 2/3 succeeded
        assert output.confidence_score == pytest.approx(2 / 3, abs=0.01)

    @pytest.mark.asyncio
    async def test_zero_tools_gives_zero_confidence(self) -> None:
        agent, _ = _make_agent(tool_results=[])
        output = await agent.transform(_make_input())
        assert output.confidence_score == 0.0

    @pytest.mark.asyncio
    async def test_state_mutations_reflected_in_output(self) -> None:
        """Planner mutates state; agent must reflect those mutations in output."""

        async def _mutating_execute(state: QueryTransformState) -> list[ToolResult]:
            state.working_query = "normalized query"
            state.rewritten_queries = ["rw1", "rw2"]
            state.keyword_queries = ["kw1"]
            state.semantic_queries = ["sem1"]
            state.decomposed_queries = ["sub1", "sub2"]
            state.extracted_entities = ["RAG", "LLM"]
            state.inferred_topics = ["NLP"]
            state.retrieval_strategy = RetrievalStrategy.SEMANTIC
            state.retrieval_intent = RetrievalIntent.CONCEPTUAL
            state.hypothetical_document = "A hypothetical passage about RAG."
            state.ambiguity_score = 0.3
            state.retriever_hints.top_k = 20
            return [ToolResult(tool_name="mock", success=True)]

        config = QueryTransformConfig(tools=[])
        mock_planner = MagicMock()
        mock_planner.execute = _mutating_execute

        agent = QueryTransformAgent(
            planner=mock_planner,
            config=config,
            tool_registry=ToolRegistry(),
        )
        output = await agent.transform(_make_input())

        assert output.normalized_query == "normalized query"
        assert output.rewritten_queries == ["rw1", "rw2"]
        assert output.keyword_queries == ["kw1"]
        assert output.semantic_queries == ["sem1"]
        assert output.decomposed_queries == ["sub1", "sub2"]
        assert output.inferred_entities == ["RAG", "LLM"]
        assert output.inferred_topics == ["NLP"]
        assert output.retrieval_strategy == RetrievalStrategy.SEMANTIC
        assert output.retrieval_intent == RetrievalIntent.CONCEPTUAL
        assert output.hypothetical_document == "A hypothetical passage about RAG."
        assert output.ambiguity_score == pytest.approx(0.3)
        assert output.retriever_hints.top_k == 20

    @pytest.mark.asyncio
    async def test_query_lists_capped_by_config(self) -> None:
        async def _mutating_execute(state: QueryTransformState) -> list[ToolResult]:
            state.rewritten_queries = ["r1", "r2", "r3", "r4", "r5"]
            state.keyword_queries = ["k1", "k2", "k3", "k4"]
            return []

        config = QueryTransformConfig(
            tools=[],
            max_rewritten_queries=2,
            max_keyword_queries=3,
        )
        mock_planner = MagicMock()
        mock_planner.execute = _mutating_execute

        agent = QueryTransformAgent(
            planner=mock_planner, config=config, tool_registry=ToolRegistry()
        )
        output = await agent.transform(_make_input())

        assert len(output.rewritten_queries) == 2
        assert len(output.keyword_queries) == 3

    @pytest.mark.asyncio
    async def test_output_deduplicates_lists(self) -> None:
        async def _mutating_execute(state: QueryTransformState) -> list[ToolResult]:
            state.rewritten_queries = ["dup", "dup", "unique"]
            return []

        mock_planner = MagicMock()
        mock_planner.execute = _mutating_execute

        agent = QueryTransformAgent(
            planner=mock_planner,
            config=QueryTransformConfig(tools=[]),
            tool_registry=ToolRegistry(),
        )
        output = await agent.transform(_make_input())
        assert output.rewritten_queries.count("dup") == 1

    @pytest.mark.asyncio
    async def test_metrics_emitted_on_success(self) -> None:
        agent, metrics = _make_agent(
            tool_results=[ToolResult(tool_name="t", success=True, tokens_used=50)]
        )
        await agent.transform(_make_input())

        latency_metrics = metrics.get_metrics("query_transform.latency_ms")
        counter_metrics = metrics.get_metrics("query_transform.executions")
        token_metrics = metrics.get_metrics("query_transform.tokens_used")

        assert len(latency_metrics) == 1
        assert len(counter_metrics) == 1
        assert len(token_metrics) == 1
        assert token_metrics[0].value == 50.0

    @pytest.mark.asyncio
    async def test_transform_raises_on_planner_exception(self) -> None:
        mock_planner = MagicMock()
        mock_planner.execute = AsyncMock(side_effect=RuntimeError("planner exploded"))

        agent = QueryTransformAgent(
            planner=mock_planner,
            config=QueryTransformConfig(tools=[]),
            tool_registry=ToolRegistry(),
        )
        with pytest.raises(RuntimeError):
            await agent.transform(_make_input())

    @pytest.mark.asyncio
    async def test_applied_tools_in_output(self) -> None:
        async def _mutating_execute(state: QueryTransformState) -> list[ToolResult]:
            state.applied_tools = ["tool_a", "tool_b"]
            return [
                ToolResult(tool_name="tool_a", success=True),
                ToolResult(tool_name="tool_b", success=True),
            ]

        mock_planner = MagicMock()
        mock_planner.execute = _mutating_execute

        agent = QueryTransformAgent(
            planner=mock_planner,
            config=QueryTransformConfig(tools=[]),
            tool_registry=ToolRegistry(),
        )
        output = await agent.transform(_make_input())
        assert "tool_a" in output.applied_tools
        assert "tool_b" in output.applied_tools

    @pytest.mark.asyncio
    async def test_transformation_trace_in_output(self) -> None:
        async def _mutating_execute(state: QueryTransformState) -> list[ToolResult]:
            state.record_transformation("t1", "desc", "before", "after")
            return []

        mock_planner = MagicMock()
        mock_planner.execute = _mutating_execute

        agent = QueryTransformAgent(
            planner=mock_planner,
            config=QueryTransformConfig(tools=[]),
            tool_registry=ToolRegistry(),
        )
        output = await agent.transform(_make_input())
        assert len(output.transformation_trace) == 1
        assert output.transformation_trace[0]["tool"] == "t1"

    @pytest.mark.asyncio
    async def test_reasoning_assembled_from_parts(self) -> None:
        async def _mutating_execute(state: QueryTransformState) -> list[ToolResult]:
            state.add_reasoning("First insight")
            state.add_reasoning("Second insight")
            return []

        mock_planner = MagicMock()
        mock_planner.execute = _mutating_execute

        agent = QueryTransformAgent(
            planner=mock_planner,
            config=QueryTransformConfig(tools=[]),
            tool_registry=ToolRegistry(),
        )
        output = await agent.transform(_make_input())
        assert "First insight" in output.reasoning
        assert "Second insight" in output.reasoning


# ---------------------------------------------------------------------------
# _dedup helper
# ---------------------------------------------------------------------------


class TestDedup:
    def test_removes_duplicates(self) -> None:
        assert _dedup(["a", "b", "a", "c"]) == ["a", "b", "c"]

    def test_preserves_order(self) -> None:
        assert _dedup(["c", "a", "b"]) == ["c", "a", "b"]

    def test_removes_empty_strings(self) -> None:
        assert _dedup(["a", "", "b"]) == ["a", "b"]

    def test_empty_input(self) -> None:
        assert _dedup([]) == []
