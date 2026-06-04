"""
Unit tests for QueryTransform schemas.

Validates:
  - Field defaults and constraints
  - Enum membership
  - State mutation helpers
  - Config validation
"""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from packages.retrieval.query_transform.schemas import (
    AnswerType,
    LLMProviderConfig,
    Message,
    QueryTransformConfig,
    QueryTransformInput,
    QueryTransformOutput,
    QueryTransformState,
    RetrievalIntent,
    RetrievalStrategy,
    RetrieverHints,
    TemporalConstraint,
    ToolConfig,
    ToolExecutionConfig,
    ToolResult,
)


# ---------------------------------------------------------------------------
# QueryTransformInput
# ---------------------------------------------------------------------------


class TestQueryTransformInput:
    def test_minimal_input(self) -> None:
        inp = QueryTransformInput(user_query="What is RAG?")
        assert inp.user_query == "What is RAG?"
        assert inp.conversation_history == []
        assert inp.user_context is None
        assert inp.request_id is not None

    def test_empty_query_rejected(self) -> None:
        with pytest.raises(ValidationError):
            QueryTransformInput(user_query="")

    def test_extra_fields_rejected(self) -> None:
        with pytest.raises(ValidationError):
            QueryTransformInput(user_query="test", unknown_field="x")  # type: ignore[call-arg]

    def test_full_input(self) -> None:
        inp = QueryTransformInput(
            user_query="Explain transformers",
            conversation_history=[Message(role="user", content="Hi")],
            user_context={"role": "engineer"},
            retrieval_context={"index": "docs"},
            system_constraints={"max_queries": 3},
        )
        assert len(inp.conversation_history) == 1
        assert inp.user_context == {"role": "engineer"}


# ---------------------------------------------------------------------------
# QueryTransformOutput
# ---------------------------------------------------------------------------


class TestQueryTransformOutput:
    def test_minimal_output(self) -> None:
        out = QueryTransformOutput(normalized_query="What is RAG?")
        assert out.normalized_query == "What is RAG?"
        assert out.rewritten_queries == []
        assert out.confidence_score == 0.0
        assert out.retrieval_strategy == RetrievalStrategy.HYBRID
        assert out.retrieval_intent == RetrievalIntent.UNKNOWN

    def test_confidence_bounds(self) -> None:
        with pytest.raises(ValidationError):
            QueryTransformOutput(normalized_query="q", confidence_score=1.5)
        with pytest.raises(ValidationError):
            QueryTransformOutput(normalized_query="q", confidence_score=-0.1)

    def test_extra_fields_allowed(self) -> None:
        # extra="allow" on output for forward compatibility
        out = QueryTransformOutput(normalized_query="q", future_field="x")
        assert out.model_extra.get("future_field") == "x"  # type: ignore[attr-defined]


# ---------------------------------------------------------------------------
# QueryTransformState
# ---------------------------------------------------------------------------


class TestQueryTransformState:
    def test_record_transformation(self, base_state: QueryTransformState) -> None:
        base_state.record_transformation(
            tool_name="test_tool",
            description="Test change",
            before="original",
            after="modified",
            extra={"key": "value"},
        )
        assert len(base_state.transformations) == 1
        t = base_state.transformations[0]
        assert t["tool"] == "test_tool"
        assert t["before"] == "original"
        assert t["after"] == "modified"
        assert t["extra"] == {"key": "value"}

    def test_applied_tools_deduplication(self, base_state: QueryTransformState) -> None:
        base_state.record_transformation("tool_a", "d", "b", "a")
        base_state.record_transformation("tool_a", "d2", "b2", "a2")  # same tool
        assert base_state.applied_tools.count("tool_a") == 1

    def test_add_reasoning(self, base_state: QueryTransformState) -> None:
        base_state.add_reasoning("Part one")
        base_state.add_reasoning("Part two")
        reasoning = base_state.build_reasoning()
        assert "Part one" in reasoning
        assert "Part two" in reasoning
        assert " | " in reasoning

    def test_extra_fields_allowed(self, base_state: QueryTransformState) -> None:
        base_state.intermediate_outputs["custom_key"] = {"data": 42}
        assert base_state.intermediate_outputs["custom_key"] == {"data": 42}


# ---------------------------------------------------------------------------
# ToolResult
# ---------------------------------------------------------------------------


class TestToolResult:
    def test_success_result(self) -> None:
        r = ToolResult(tool_name="my_tool", success=True, latency_ms=12.5)
        assert r.success is True
        assert r.error is None
        assert r.latency_ms == 12.5

    def test_failure_result(self) -> None:
        r = ToolResult(tool_name="my_tool", success=False, error="timeout")
        assert r.success is False
        assert r.error == "timeout"

    def test_extra_fields_rejected(self) -> None:
        with pytest.raises(ValidationError):
            ToolResult(tool_name="t", success=True, unknown="x")  # type: ignore[call-arg]


# ---------------------------------------------------------------------------
# QueryTransformConfig
# ---------------------------------------------------------------------------


class TestQueryTransformConfig:
    def test_defaults(self) -> None:
        cfg = QueryTransformConfig(tools=[], llm=LLMProviderConfig(provider="mock", model="mock-model"))
        assert cfg.max_rewritten_queries == 3
        assert cfg.ambiguity_threshold == 0.6
        assert cfg.default_retrieval_strategy == RetrievalStrategy.HYBRID

    def test_max_queries_bounds(self) -> None:
        with pytest.raises(ValidationError):
            QueryTransformConfig(tools=[], llm=LLMProviderConfig(provider="mock", model="mock-model"), max_rewritten_queries=0)
        with pytest.raises(ValidationError):
            QueryTransformConfig(tools=[], llm=LLMProviderConfig(provider="mock", model="mock-model"), max_rewritten_queries=11)

    def test_tool_ordering(self) -> None:
        cfg = QueryTransformConfig(
            tools=[
                ToolExecutionConfig(name="b", order=20),
                ToolExecutionConfig(name="a", order=10),
            ],
            llm=LLMProviderConfig(provider="mock", model="mock-model"),
        )
        # Config stores as-is; ordering is done by the registry
        assert cfg.tools[0].name == "b"

    def test_prompt_overrides(self) -> None:
        cfg = QueryTransformConfig(
            tools=[],
            prompt_overrides={"query_rewrite": "custom template"},
            llm=LLMProviderConfig(provider="mock", model="mock-model"),
        )
        assert cfg.prompt_overrides["query_rewrite"] == "custom template"


# ---------------------------------------------------------------------------
# RetrieverHints
# ---------------------------------------------------------------------------


class TestRetrieverHints:
    def test_defaults(self) -> None:
        hints = RetrieverHints()
        assert hints.top_k == 10
        assert hints.use_mmr is False
        assert hints.fetch_parent_chunks is False

    def test_top_k_bounds(self) -> None:
        with pytest.raises(ValidationError):
            RetrieverHints(top_k=0)
        with pytest.raises(ValidationError):
            RetrieverHints(top_k=201)

    def test_extra_fields_allowed(self) -> None:
        hints = RetrieverHints(custom_param="value")  # type: ignore[call-arg]
        assert hints.model_extra.get("custom_param") == "value"  # type: ignore[attr-defined]
