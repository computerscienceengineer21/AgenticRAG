from __future__ import annotations

from types import SimpleNamespace

import pytest
import yaml

from packages.core.context import ExecutionContext
from packages.core.registry import ToolRegistry
from packages.orchestration.decision_engine import DecisionEngine
from packages.orchestration.query_policy import QueryPolicyEngine
from packages.orchestration.planner import PlannerAgent, _is_supported_reranker_model
from packages.orchestration.workflow_context import WorkflowContext
from packages.shared.types import Query


def _make_planner() -> PlannerAgent:
    return PlannerAgent(
        decision_engine=DecisionEngine(),
        tool_registry=ToolRegistry(),
    )


def test_build_retrieval_strategy_uses_typed_signals_and_code_owned_policy(monkeypatch) -> None:
    planner = _make_planner()

    class _FakeLLM:
        def invoke(self, prompt: str):
            return SimpleNamespace(
                content="""
                {
                  "query_type": "multi-hop",
                  "is_query_clear": true,
                  "ambiguity_type": "none",
                  "complexity": "complex",
                  "answer_shape": "explanatory",
                  "domain": "general",
                  "needs_decomposition": true,
                  "needs_comparison": false,
                  "needs_temporal_resolution": false,
                  "need_diversity": true,
                  "planner_confidence": 0.91,
                  "reason": "Requires evidence across multiple facts."
                }
                """
            )

    monkeypatch.setattr("packages.orchestration.planner.llm", _FakeLLM())

    strategy = planner.build_retrieval_strategy_with_llm(
        query_text="What is the capital of France and what is its population?",
        query_type="multi-hop",
    )

    assert strategy["query_type"] == "multi-hop"
    assert strategy["query_transform"]["type_transformation"] == "sub_query_decomposition"
    assert strategy["retrieval"]["retrieval_type"] == "hybrid"
    assert strategy["retrieval"]["initial_k"] >= 32
    assert strategy["reranking"]["enabled"] is True
    assert strategy["generation"]["strategy"] == "standard"
    assert strategy["query_signals"]["planner_confidence"] == pytest.approx(0.91)


def test_query_policy_can_be_overridden_via_yaml_file(monkeypatch, tmp_path) -> None:
    planner = _make_planner()
    custom_policy = tmp_path / "query_policy.yaml"
    custom_policy.write_text(
        yaml.safe_dump(
            {
                "version": 1,
                "default_profile": {
                    "retrieval_type": "hybrid",
                    "initial_k": 15,
                    "type_transformation": "semantic_rewrite",
                    "generation_strategy": "standard",
                    "final_k": 8,
                },
                "query_type_profiles": {
                    "factual": {
                        "retrieval_type": "dense",
                        "initial_k": 14,
                        "type_transformation": "semantic_rewrite",
                        "generation_strategy": "structured",
                        "final_k": 6,
                    }
                },
                "adjustments": [],
                "policy": {
                    "initial_k_min": 5,
                    "initial_k_max": 60,
                    "final_k_min": 3,
                    "final_k_max": 15,
                    "mmr_fetch_k_max": 60,
                    "mmr_lambda": 0.65,
                    "rerank_candidate_k_max": 50,
                    "rerank_cascading_min_candidate_k": 35,
                    "large_rerank_min_initial_k": 28,
                    "token_budget_constrained_min_initial_k": 28,
                    "clarity_transformations": {"none": "none"},
                    "mmr_query_types": [],
                    "rerank_retrieval_types": ["dense"],
                    "rerank_query_types": [],
                    "compression_query_types": [],
                    "long_context_query_types": [],
                    "large_rerank_query_types": [],
                    "reranker_models": {
                        "default": "cross-encoder/ms-marco-MiniLM-L-6-v2",
                        "large": "bge-reranker-large",
                        "code": "code_aware",
                    },
                },
            }
        ),
        encoding="utf-8",
    )
    planner.query_policy_engine = planner.query_policy_engine.__class__(str(custom_policy))

    class _EmptyLLM:
        def invoke(self, prompt: str):
            return SimpleNamespace(content="")

    monkeypatch.setattr("packages.orchestration.planner.llm", _EmptyLLM())

    strategy = planner.build_retrieval_strategy_with_llm(
        query_text="What is hybrid search?",
        query_type="factual",
    )

    assert strategy["retrieval"]["retrieval_type"] == "dense"
    assert strategy["retrieval"]["initial_k"] == 14
    assert strategy["generation"]["strategy"] == "structured"
    assert strategy["reranking"]["enabled"] is True


def test_fallback_query_signal_inference_handles_comparison_queries(monkeypatch) -> None:
    planner = _make_planner()

    class _EmptyLLM:
        def invoke(self, prompt: str):
            return SimpleNamespace(content="")

    monkeypatch.setattr("packages.orchestration.planner.llm", _EmptyLLM())

    strategy = planner.build_retrieval_strategy_with_llm(
        query_text="What is the difference between savings and current account?",
        query_type="conceptual",
    )

    assert strategy["query_type"] == "comparison"
    assert strategy["query_transform"]["type_transformation"] == "comparison_query_generation"
    assert strategy["retrieval"]["retrieval_type"] == "hybrid"
    assert strategy["reranking"]["enabled"] is True
    assert strategy["generation"]["strategy"] == "structured"


def test_planner_accepts_bedrock_reranker_model_identifiers() -> None:
    assert _is_supported_reranker_model("bedrock_default") is True
    assert _is_supported_reranker_model("bedrock:arn:aws:bedrock:us-east-1:123:model/test") is True
    assert _is_supported_reranker_model("arn:aws:bedrock:us-east-1:123:model/test") is True


@pytest.mark.asyncio
async def test_build_execution_plan_wires_policy_selected_parameters(monkeypatch) -> None:
    planner = _make_planner()

    class _FakeLLM:
        def invoke(self, prompt: str):
            return SimpleNamespace(
                content="""
                {
                  "query_type": "factual",
                  "is_query_clear": true,
                  "ambiguity_type": "none",
                  "complexity": "simple",
                  "answer_shape": "factoid",
                  "domain": "financial",
                  "needs_decomposition": false,
                  "needs_comparison": false,
                  "needs_temporal_resolution": false,
                  "need_diversity": false,
                  "should_query_transform": false,
                  "query_transform_reason": "Clear simple factual lookup.",
                  "should_rerank": false,
                  "need_high_precision": false,
                  "rerank_model_preference": "low_latency",
                  "rerank_reason": "Simple factoid lookup.",
                  "planner_confidence": 0.82,
                  "reason": "Direct fact lookup."
                }
                """
            )

    monkeypatch.setattr("packages.orchestration.planner.llm", _FakeLLM())

    query = Query(
        id="q1",
        text="How many types of credit cards are offered by ICICI Bank?",
        metadata={"response_style": "comprehensive"},
    )
    workflow_context = WorkflowContext(query=query)

    plan = await planner.build_execution_plan(
        query=query,
        workflow_context=workflow_context,
        context=ExecutionContext(),
    )

    assert plan.metadata["query_signals"]["query_type"] == "factual"
    assert plan.metadata["query_signals"]["should_query_transform"] is False
    assert plan.metadata.get("query_transform_skipped") is True
    assert plan.steps[0].agent_name == "RetrievalAgent"
    assert all(step.agent_name != "QueryTransformAgent" for step in plan.steps)
    assert plan.steps[0].parameters["strategy"] == "sparse"
    assert plan.steps[0].parameters["top_k"] == 8
    assert plan.steps[-1].agent_name == "GenerationAgent"
    assert plan.steps[-1].parameters["strategy"] == "standard"
    assert plan.steps[-1].input_data["response_style"] == "comprehensive"


@pytest.mark.asyncio
async def test_build_execution_plan_keeps_transform_for_clear_multi_hop(monkeypatch) -> None:
    planner = _make_planner()

    class _FakeLLM:
        def invoke(self, prompt: str):
            return SimpleNamespace(
                content="""
                {
                  "query_type": "multi-hop",
                  "is_query_clear": true,
                  "ambiguity_type": "none",
                  "complexity": "simple",
                  "answer_shape": "explanatory",
                  "domain": "general",
                  "needs_decomposition": true,
                  "needs_comparison": false,
                  "needs_temporal_resolution": false,
                  "need_diversity": false,
                  "should_query_transform": true,
                  "query_transform_reason": "Multi-hop query needs decomposition.",
                  "should_rerank": true,
                  "need_high_precision": true,
                  "rerank_model_preference": "balanced",
                  "rerank_reason": "Multi-hop reasoning needs ordered chunks.",
                  "planner_confidence": 0.88,
                  "reason": "Multi-step reasoning required."
                }
                """
            )

    monkeypatch.setattr("packages.orchestration.planner.llm", _FakeLLM())

    query = Query(
        id="q2",
        text="What is the capital of France and what is its population?",
    )
    workflow_context = WorkflowContext(query=query)

    plan = await planner.build_execution_plan(
        query=query,
        workflow_context=workflow_context,
        context=ExecutionContext(),
    )

    assert plan.metadata["query_signals"]["should_query_transform"] is True
    assert plan.metadata.get("query_transform_skipped") is not True
    assert plan.steps[0].agent_name == "QueryTransformAgent"
    assert plan.steps[1].agent_name == "RetrievalAgent"


@pytest.mark.asyncio
async def test_build_execution_plan_keeps_transform_for_unclear_factual(monkeypatch) -> None:
    planner = _make_planner()

    class _FakeLLM:
        def invoke(self, prompt: str):
            return SimpleNamespace(
                content="""
                {
                  "query_type": "factual",
                  "is_query_clear": false,
                  "ambiguity_type": "too_broad",
                  "complexity": "simple",
                  "answer_shape": "factoid",
                  "domain": "financial",
                  "needs_decomposition": false,
                  "needs_comparison": false,
                  "needs_temporal_resolution": false,
                  "need_diversity": false,
                  "should_query_transform": true,
                  "query_transform_reason": "Query scope is too broad and needs narrowing.",
                  "should_rerank": true,
                  "need_high_precision": false,
                  "rerank_model_preference": "balanced",
                  "rerank_reason": "Broad factual query benefits from reranking.",
                  "planner_confidence": 0.7,
                  "reason": "Query scope is too broad."
                }
                """
            )

    monkeypatch.setattr("packages.orchestration.planner.llm", _FakeLLM())

    query = Query(id="q3", text="Tell me about bank accounts.")
    workflow_context = WorkflowContext(query=query)

    plan = await planner.build_execution_plan(
        query=query,
        workflow_context=workflow_context,
        context=ExecutionContext(),
    )

    assert plan.metadata.get("query_transform_skipped") is not True
    assert plan.steps[0].agent_name == "QueryTransformAgent"


def test_should_skip_query_transform_only_for_clear_simple_factual_or_conceptual() -> None:
    engine = QueryPolicyEngine()

    skip, reason = engine.should_skip_query_transform(
        {
            "query_type": "factual",
            "is_query_clear": True,
            "ambiguity_type": "none",
            "complexity": "simple",
        }
    )
    assert skip is True
    assert "factual" in reason

    skip, _ = engine.should_skip_query_transform(
        {
            "query_type": "factual",
            "is_query_clear": True,
            "ambiguity_type": "none",
            "complexity": "moderate",
        }
    )
    assert skip is False

    skip, _ = engine.should_skip_query_transform(
        {
            "query_type": "multi-hop",
            "is_query_clear": True,
            "ambiguity_type": "none",
            "complexity": "simple",
        }
    )
    assert skip is False

    skip, _ = engine.should_skip_query_transform(
        {
            "query_type": "factual",
            "is_query_clear": False,
            "ambiguity_type": "too_broad",
            "complexity": "simple",
        }
    )
    assert skip is False


def test_validate_query_transform_decision_rejects_inconsistent_skip() -> None:
    engine = QueryPolicyEngine()

    assert engine.validate_query_transform_decision(
        {
            "query_type": "factual",
            "is_query_clear": True,
            "ambiguity_type": "none",
            "complexity": "simple",
            "should_query_transform": False,
        }
    ) is True

    assert engine.validate_query_transform_decision(
        {
            "query_type": "multi-hop",
            "is_query_clear": True,
            "ambiguity_type": "none",
            "complexity": "simple",
            "should_query_transform": False,
        }
    ) is False

    assert engine.validate_query_transform_decision(
        {
            "query_type": "factual",
            "is_query_clear": False,
            "ambiguity_type": "too_broad",
            "complexity": "simple",
            "should_query_transform": False,
        }
    ) is False


@pytest.mark.asyncio
async def test_build_execution_plan_falls_back_when_llm_skip_decision_is_invalid(monkeypatch) -> None:
    planner = _make_planner()

    class _FakeLLM:
        def invoke(self, prompt: str):
            return SimpleNamespace(
                content="""
                {
                  "query_type": "multi-hop",
                  "is_query_clear": true,
                  "ambiguity_type": "none",
                  "complexity": "simple",
                  "answer_shape": "explanatory",
                  "domain": "general",
                  "needs_decomposition": true,
                  "needs_comparison": false,
                  "needs_temporal_resolution": false,
                  "need_diversity": false,
                  "should_query_transform": false,
                  "query_transform_reason": "Incorrect skip decision.",
                  "should_rerank": true,
                  "need_high_precision": true,
                  "rerank_model_preference": "balanced",
                  "rerank_reason": "Multi-hop needs ordered chunks.",
                  "planner_confidence": 0.88,
                  "reason": "Multi-step reasoning required."
                }
                """
            )

    monkeypatch.setattr("packages.orchestration.planner.llm", _FakeLLM())

    query = Query(
        id="q4",
        text="What is the capital of France and what is its population?",
    )
    workflow_context = WorkflowContext(query=query)

    plan = await planner.build_execution_plan(
        query=query,
        workflow_context=workflow_context,
        context=ExecutionContext(),
    )

    assert plan.metadata.get("query_transform_skipped") is not True
    assert plan.steps[0].agent_name == "QueryTransformAgent"
