"""Tests for the probe retrieval step the planner adds ahead of query transform."""

from __future__ import annotations

from unittest.mock import MagicMock

import pytest

from packages.orchestration.planner import PlannerAgent
from packages.orchestration.workflow_context import WorkflowContext
from packages.shared.config import Settings
from packages.shared.types import Query


@pytest.fixture
def planner() -> PlannerAgent:
    return PlannerAgent(decision_engine=MagicMock(), tool_registry=MagicMock())


@pytest.fixture
def strategy() -> dict:
    """A minimal strategy dict of the shape build_retrieval_strategy_with_llm returns."""
    return {
        "query_type": "conceptual",
        "reason": "test",
        # Complex enough that the policy does not skip the transform — which is
        # exactly the case a probe is meant to help with.
        "query_signals": {
            "should_query_transform": True,
            "signals_from_llm": False,
            "is_query_clear": True,
            "ambiguity_type": "none",
            "complexity": "complex",
            "query_type": "analytical",
        },
        "query_transform": {
            "is_query_clear": True,
            "ambiguity_type": "none",
            "clarity_transformation": "none",
            "type_transformation": "semantic_rewrite",
        },
        "retrieval": {
            "retrieval_type": "hybrid",
            "initial_k": 8,
            "query_variants": 1,
            "split_k_across_variants": False,
        },
        "mmr": {"enabled": False, "fetch_k": 20, "lambda_mult": 0.5},
        "reranking": {"enabled": False, "mode": "single", "candidate_k": 20, "model": "m"},
        "context": {
            "final_k": 5,
            "token_budget_constrained": False,
            "compression_enabled": False,
            "long_context_available": True,
        },
        "generation": {"strategy": "standard"},
    }


async def _build(planner: PlannerAgent, strategy: dict, monkeypatch, **planning_overrides):
    settings = Settings()
    for key, value in planning_overrides.items():
        setattr(settings.planning, key, value)
    # The table step is orthogonal here and would only add noise to the assertions.
    settings.table.query_enabled = False

    monkeypatch.setattr(
        "packages.orchestration.planner.get_settings", lambda: settings
    )
    monkeypatch.setattr(
        planner, "build_retrieval_strategy_with_llm", lambda **_: strategy
    )

    query = Query(id="q1", text="what did each branch charge in FY25?", metadata={})
    return await planner.build_execution_plan(query, WorkflowContext(query=query), MagicMock())


def _agents(plan) -> list[str]:
    return [step.agent_name for step in plan.steps]


@pytest.mark.asyncio
async def test_probe_is_absent_by_default(planner, strategy, monkeypatch):
    """The feature ships off: the pipeline must be byte-for-byte its old self."""
    plan = await _build(planner, strategy, monkeypatch)

    assert _agents(plan) == ["QueryTransformAgent", "RetrievalAgent", "GenerationAgent"]
    assert not plan.metadata.get("probe_retrieval")


@pytest.mark.asyncio
async def test_probe_runs_before_transform_and_feeds_it(planner, strategy, monkeypatch):
    plan = await _build(planner, strategy, monkeypatch, probe_enabled=True, probe_top_k=40)

    assert _agents(plan) == [
        "RetrievalAgent",
        "QueryTransformAgent",
        "RetrievalAgent",
        "GenerationAgent",
    ]
    probe, transform, answering, _ = plan.steps

    assert plan.metadata["probe_retrieval"] is True
    assert probe.input_data["probe"] is True
    assert probe.parameters["top_k"] == 40
    assert probe.dependencies == []
    # The transform step waits on the probe; the answering pass waits on the transform.
    assert transform.dependencies == [probe.step_id]
    assert answering.dependencies == [transform.step_id]
    assert "probe" not in answering.input_data


@pytest.mark.asyncio
async def test_probe_is_skipped_when_the_transform_is(planner, strategy, monkeypatch):
    """Nothing downstream would read the digest, so the probe would be pure cost."""
    strategy["query_signals"] = {
        "should_query_transform": False,
        "signals_from_llm": True,
        "query_transform_reason": "clear factual query",
    }
    planner.query_policy_engine.validate_query_transform_decision = lambda _: True

    plan = await _build(planner, strategy, monkeypatch, probe_enabled=True)

    assert _agents(plan) == ["RetrievalAgent", "GenerationAgent"]
    assert plan.metadata["query_transform_skipped"] is True
    assert not plan.metadata.get("probe_retrieval")


@pytest.mark.asyncio
async def test_probe_marker_never_reaches_retrieval_parameters(planner, strategy, monkeypatch):
    """`probe` is a plan annotation; a retrieval strategy must never receive it."""
    plan = await _build(planner, strategy, monkeypatch, probe_enabled=True)

    probe = plan.steps[0]
    assert "probe" not in probe.parameters
