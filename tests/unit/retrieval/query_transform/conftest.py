"""
Shared fixtures for QueryTransformAgent unit tests.

All LLM calls are mocked — tests run without any API keys or network.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional
from unittest.mock import AsyncMock, MagicMock
from uuid import uuid4

import pytest

from packages.retrieval.query_transform.llm.base import BaseLLMClient, LLMResponse
from packages.retrieval.query_transform.prompts.registry import PromptRegistry
from packages.retrieval.query_transform.prompts.renderer import PromptRenderer
from packages.retrieval.query_transform.schemas import (
    AnswerType,
    LLMProviderConfig,
    QueryTransformConfig,
    QueryTransformState,
    RetrievalIntent,
    RetrievalStrategy,
    RetrieverHints,
    TemporalConstraint,
    ToolConfig,
    ToolExecutionConfig,
)


# ---------------------------------------------------------------------------
# Mock LLM client
# ---------------------------------------------------------------------------


class MockLLMClient(BaseLLMClient):
    """
    Deterministic mock LLM client for testing.

    Callers configure responses via ``set_response()``.
    Defaults to returning an empty JSON object ``{}``.
    """

    def __init__(self) -> None:
        super().__init__(LLMProviderConfig(provider="mock", model="mock-model"))
        self._responses: Dict[str, str] = {}
        self._default_response = "{}"
        self.call_count = 0
        self.last_prompt: Optional[str] = None

    def set_response(self, key: str, json_str: str) -> None:
        """Register a response string for prompts containing ``key``."""
        self._responses[key] = json_str

    def set_default(self, json_str: str) -> None:
        """Set the fallback response for unmatched prompts."""
        self._default_response = json_str

    async def complete(
        self,
        prompt: str,
        system_prompt: Optional[str] = None,
        **kwargs: Any,
    ) -> LLMResponse:
        self.call_count += 1
        self.last_prompt = prompt

        # Find first matching key
        for key, response in self._responses.items():
            if key in prompt:
                return LLMResponse(content=response, tokens_used=10, model="mock")

        return LLMResponse(
            content=self._default_response, tokens_used=5, model="mock"
        )


# ---------------------------------------------------------------------------
# Core fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def mock_llm() -> MockLLMClient:
    """A fresh MockLLMClient for each test."""
    return MockLLMClient()


@pytest.fixture
def prompt_registry() -> PromptRegistry:
    """Default prompt registry with all built-in templates."""
    return PromptRegistry(version="v1")


@pytest.fixture
def prompt_renderer() -> PromptRenderer:
    """Non-strict renderer (undefined vars → empty string)."""
    return PromptRenderer(strict=False)


@pytest.fixture
def tool_config() -> ToolConfig:
    """Default ToolConfig with no extras."""
    return ToolConfig(enabled=True, timeout_seconds=30.0)


@pytest.fixture
def base_state() -> QueryTransformState:
    """Minimal QueryTransformState for a simple query."""
    return QueryTransformState(
        original_query="What is retrieval-augmented generation?",
        working_query="What is retrieval-augmented generation?",
        request_id=uuid4(),
    )


@pytest.fixture
def rich_state() -> QueryTransformState:
    """State pre-populated with entities and topics (simulates upstream tools)."""
    state = QueryTransformState(
        original_query="How does RAG compare to fine-tuning for LLMs in 2024?",
        working_query="How does RAG compare to fine-tuning for LLMs in 2024?",
        request_id=uuid4(),
    )
    state.extracted_entities = ["RAG", "fine-tuning", "LLMs"]
    state.inferred_topics = ["machine learning", "NLP"]
    state.retrieval_intent = RetrievalIntent.COMPARATIVE
    return state


@pytest.fixture
def minimal_config() -> QueryTransformConfig:
    """
    Minimal QueryTransformConfig with a single tool enabled.
    Used for agent-level tests that don't need the full pipeline.
    """
    return QueryTransformConfig(
        tools=[
            ToolExecutionConfig(
                name="query_rewrite",
                enabled=True,
                order=10,
                config=ToolConfig(max_queries=2),  # type: ignore[call-arg]
            )
        ],
        llm=LLMProviderConfig(provider="mock", model="mock-model"),
        max_rewritten_queries=2,
    )


@pytest.fixture
def full_config() -> QueryTransformConfig:
    """Full pipeline config with all tools enabled."""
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
        llm=LLMProviderConfig(provider="mock", model="mock-model"),
    )
