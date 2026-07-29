"""
Integration tests for the full QueryTransformAgent pipeline.

These tests wire the real factory, real tools, and a MockLLMClient
to verify end-to-end behaviour without hitting any external APIs.

Marked with @pytest.mark.integration so they can be run separately:
    pytest -m integration
"""

from __future__ import annotations

import json
from typing import Any, Dict, Optional
from unittest.mock import AsyncMock

import pytest

from packages.core.metrics import InMemoryMetricsCollector
from packages.core.registry import ToolRegistry
from packages.retrieval.query_transform.factory import QueryTransformAgentFactory
from packages.retrieval.query_transform.llm.base import BaseLLMClient, LLMResponse
from packages.retrieval.query_transform.schemas import (
    LLMProviderConfig,
    QueryTransformConfig,
    QueryTransformInput,
    RetrievalStrategy,
    ToolConfig,
    ToolExecutionConfig,
)


# ---------------------------------------------------------------------------
# Scripted mock LLM — returns different responses per tool prompt keyword
# ---------------------------------------------------------------------------


class ScriptedLLMClient(BaseLLMClient):
    """Returns pre-scripted JSON responses keyed by prompt substring."""

    SCRIPTS: Dict[str, str] = {
        "ambiguity": json.dumps({
            "ambiguity_score": 0.3,
            "ambiguity_reasons": [],
            "clarified_query": "What is retrieval-augmented generation?",
        }),
        "acronym": json.dumps({
            "expansions": {},
            "expanded_query": "",
        }),
        "entities": json.dumps({
            "entities": ["RAG", "LLM"],
            "topics": ["NLP", "information retrieval"],
            "document_types": ["paper"],
            "expected_answer_type": "long_explanation",
        }),
        "temporal": json.dumps({
            "has_temporal_constraint": False,
            "after": None,
            "before": None,
            "relative_expression": None,
        }),
        "rewritten_queries": json.dumps({
            "rewritten_queries": [
                "Explain retrieval-augmented generation",
                "How does RAG work?",
            ],
            "normalized_query": "What is retrieval-augmented generation (RAG)?",
        }),
        "keyword_queries": json.dumps({
            "keyword_queries": ["RAG retrieval", "augmented generation LLM"],
        }),
        "semantic_queries": json.dumps({
            "semantic_queries": ["dense retrieval with language models"],
        }),
        "expanded_terms": json.dumps({
            "expanded_terms": ["vector search", "dense retrieval"],
        }),
        "decomposed_queries": json.dumps({
            "decomposed_queries": [],
            "requires_decomposition": False,
        }),
        "metadata_filters": json.dumps({
            "metadata_filters": {"language": "en"},
        }),
        "hypothetical_document": json.dumps({
            "hypothetical_document": (
                "RAG is a technique that retrieves relevant documents "
                "and uses them to augment LLM generation."
            ),
        }),
        "retrieval_strategy": json.dumps({
            "retrieval_strategy": "hybrid",
            "reasoning": "Query has both keyword and semantic signals.",
            "top_k": 12,
            "use_mmr": False,
            "fetch_parent_chunks": False,
        }),
    }

    def __init__(self) -> None:
        super().__init__(LLMProviderConfig(provider="scripted", model="scripted"))
        self.call_count = 0

    async def complete(
        self,
        prompt: str,
        system_prompt: Optional[str] = None,
        **kwargs: Any,
    ) -> LLMResponse:
        self.call_count += 1
        # Match longer, more specific prompt markers first so broad substrings
        # such as "entities" do not hijack unrelated prompts like
        # retrieval_strategy ("Has entities: ...").
        for key, response in sorted(
            self.SCRIPTS.items(),
            key=lambda item: len(item[0]),
            reverse=True,
        ):
            if key in prompt:
                return LLMResponse(content=response, tokens_used=10, model="scripted")
        return LLMResponse(content="{}", tokens_used=1, model="scripted")


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def scripted_llm() -> ScriptedLLMClient:
    return ScriptedLLMClient()


@pytest.fixture
def full_pipeline_config() -> QueryTransformConfig:
    """Full pipeline with all tools enabled."""
    tools = [
        ToolExecutionConfig(name="ambiguity_detection", enabled=True, order=10),
        ToolExecutionConfig(name="acronym_expansion", enabled=True, order=20),
        ToolExecutionConfig(name="entity_extraction", enabled=True, order=30),
        ToolExecutionConfig(name="temporal_constraint", enabled=True, order=40),
        ToolExecutionConfig(name="query_rewrite", enabled=True, order=50),
        ToolExecutionConfig(name="keyword_generation", enabled=True, order=60),
        ToolExecutionConfig(name="semantic_expansion", enabled=True, order=70),
        ToolExecutionConfig(name="synonym_expansion", enabled=True, order=80),
        ToolExecutionConfig(name="query_expansion", enabled=True, order=90),
        ToolExecutionConfig(name="decomposition", enabled=True, order=100),
        ToolExecutionConfig(name="metadata_inference", enabled=True, order=110),
        ToolExecutionConfig(name="hyde", enabled=True, order=120),
        ToolExecutionConfig(
            name="retrieval_strategy",
            enabled=True,
            order=130,
            depends_on=["entity_extraction"],
        ),
    ]
    return QueryTransformConfig(
        tools=tools,
        llm=LLMProviderConfig(provider="scripted", model="scripted"),
        max_rewritten_queries=3,
        max_keyword_queries=3,
        max_semantic_queries=3,
    )


# ---------------------------------------------------------------------------
# Integration tests
# ---------------------------------------------------------------------------


@pytest.mark.integration
class TestQueryTransformPipelineIntegration:
    """
    End-to-end pipeline tests.

    The factory is used to build the agent; the LLM is replaced with
    ScriptedLLMClient so no real API calls are made.
    """

    def _build_agent(
        self,
        config: QueryTransformConfig,
        llm: ScriptedLLMClient,
    ):
        """Build agent and inject scripted LLM into all tools."""
        from packages.retrieval.query_transform.factory import QueryTransformAgentFactory
        from packages.retrieval.query_transform.llm.factory import LLMClientFactory

        # Temporarily register scripted provider
        LLMClientFactory.register("scripted", lambda cfg: llm)

        metrics = InMemoryMetricsCollector()
        agent = QueryTransformAgentFactory.create(
            config=config,
            platform_tool_registry=ToolRegistry(),
            metrics_collector=metrics,
        )
        return agent, metrics

    @pytest.mark.asyncio
    async def test_full_pipeline_produces_valid_output(
        self, scripted_llm, full_pipeline_config
    ) -> None:
        agent, metrics = self._build_agent(full_pipeline_config, scripted_llm)

        output = await agent.transform(
            QueryTransformInput(user_query="What is retrieval-augmented generation?")
        )

        # Core query representations
        assert output.normalized_query != ""
        assert len(output.rewritten_queries) >= 1
        assert len(output.keyword_queries) >= 1
        assert len(output.semantic_queries) >= 1

        # Entities and topics
        assert "RAG" in output.inferred_entities
        assert "NLP" in output.inferred_topics

        # Retrieval plan
        assert output.retrieval_strategy == RetrievalStrategy.HYBRID
        assert output.retriever_hints.top_k == 12

        # HyDE
        assert output.hypothetical_document is not None
        assert len(output.hypothetical_document) > 10

        # Metadata
        assert output.metadata_filters.get("language") == "en"

        # Quality signals
        assert 0.0 <= output.confidence_score <= 1.0
        assert output.request_id is not None

        # Traceability
        assert len(output.applied_tools) > 0
        assert len(output.transformation_trace) > 0

    @pytest.mark.asyncio
    async def test_metrics_emitted_after_full_pipeline(
        self, scripted_llm, full_pipeline_config
    ) -> None:
        agent, metrics = self._build_agent(full_pipeline_config, scripted_llm)
        await agent.transform(
            QueryTransformInput(user_query="Explain transformers in NLP")
        )

        assert len(metrics.get_metrics("query_transform.executions")) == 1
        assert len(metrics.get_metrics("query_transform.latency_ms")) == 1

    @pytest.mark.asyncio
    async def test_output_is_deterministic_for_same_input(
        self, scripted_llm, full_pipeline_config
    ) -> None:
        """Same scripted LLM + same input → same output structure."""
        agent, _ = self._build_agent(full_pipeline_config, scripted_llm)
        inp = QueryTransformInput(user_query="What is RAG?")

        out1 = await agent.transform(inp)

        # Reset scripted LLM call count but keep same responses
        scripted_llm.call_count = 0
        out2 = await agent.transform(inp)

        assert out1.normalized_query == out2.normalized_query
        assert out1.retrieval_strategy == out2.retrieval_strategy
        assert sorted(out1.rewritten_queries) == sorted(out2.rewritten_queries)

    @pytest.mark.asyncio
    async def test_fast_config_runs_fewer_tools(
        self, scripted_llm
    ) -> None:
        """Fast config disables most tools — fewer LLM calls."""
        fast_config = QueryTransformConfig(
            tools=[
                ToolExecutionConfig(name="query_rewrite", enabled=True, order=10),
                ToolExecutionConfig(name="keyword_generation", enabled=True, order=20),
                ToolExecutionConfig(name="entity_extraction", enabled=False, order=30),
                ToolExecutionConfig(name="hyde", enabled=False, order=40),
            ],
            llm=LLMProviderConfig(provider="scripted", model="scripted"),
        )
        agent, _ = self._build_agent(fast_config, scripted_llm)
        output = await agent.transform(
            QueryTransformInput(user_query="Quick question about RAG")
        )

        # Only 2 tools ran
        assert len(output.applied_tools) <= 2
        # HyDE was disabled
        assert output.hypothetical_document is None

    @pytest.mark.asyncio
    async def test_conversation_history_passed_to_state(
        self, scripted_llm, full_pipeline_config
    ) -> None:
        from packages.retrieval.query_transform.schemas import Message

        agent, _ = self._build_agent(full_pipeline_config, scripted_llm)
        inp = QueryTransformInput(
            user_query="What about the second approach?",
            conversation_history=[
                Message(role="user", content="Tell me about RAG"),
                Message(role="assistant", content="RAG combines retrieval with generation."),
            ],
        )
        output = await agent.transform(inp)
        # Should complete without error; conversation context was available to tools
        assert output.normalized_query != ""
