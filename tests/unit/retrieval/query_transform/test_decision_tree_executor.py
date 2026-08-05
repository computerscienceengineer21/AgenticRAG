"""Tests for how planner decisions become a query-transform tool pipeline."""

from __future__ import annotations

import pytest

from packages.retrieval.query_transform.decision_tree_executor import (
    QueryTransformDecisionTreeExecutor,
)


@pytest.fixture
def executor() -> QueryTransformDecisionTreeExecutor:
    return QueryTransformDecisionTreeExecutor()


@pytest.fixture
def decomposing_decisions() -> dict:
    """Decisions that ask for the blind decomposition tool."""
    return {
        "is_query_clear": True,
        "ambiguity_type": "none",
        "clarity_transformation": "none",
        "type_transformation": "sub_query_decomposition",
    }


def _names(config) -> list[str]:
    return [tool.name for tool in config.tools]


def test_planning_is_absent_unless_asked_for(executor, decomposing_decisions):
    config = executor.build_tool_config(decomposing_decisions)

    assert "retrieval_planning" not in _names(config)
    assert "decomposition" in _names(config)


def test_planning_replaces_blind_decomposition(executor, decomposing_decisions):
    """Running both would pay for two decompositions and use the blind one nowhere."""
    config = executor.build_tool_config(decomposing_decisions, planning_enabled=True)

    names = _names(config)
    assert "retrieval_planning" in names
    assert "decomposition" not in names


def test_planning_runs_last(executor, decomposing_decisions):
    """It should read the best working_query the cheaper tools produced."""
    config = executor.build_tool_config(decomposing_decisions, planning_enabled=True)

    planning = next(t for t in config.tools if t.name == "retrieval_planning")
    assert planning.order == max(tool.order for tool in config.tools)


def test_planning_depends_on_nothing(executor, decomposing_decisions):
    """A failed cheap classifier must not silently skip the most valuable call."""
    config = executor.build_tool_config(decomposing_decisions, planning_enabled=True)

    planning = next(t for t in config.tools if t.name == "retrieval_planning")
    assert planning.depends_on == []


def test_planning_is_added_for_transformations_that_never_decomposed(executor):
    config = executor.build_tool_config(
        {
            "is_query_clear": True,
            "ambiguity_type": "none",
            "clarity_transformation": "none",
            "type_transformation": "keyword_expansion",
        },
        planning_enabled=True,
    )

    names = _names(config)
    assert "retrieval_planning" in names
    assert "keyword_generation" in names
