"""Tests for translating a retrieval plan into hops the evidence loop executes.

These cover the scheduling rules only — no retrieval, no LLM. What runs when is the
part a wrong answer is most likely to trace back to.
"""

from __future__ import annotations

import pytest

from packages.deep_research.config import DeepResearchRuntimeConfig
from packages.deep_research.loop import (
    budget_for,
    hop_waves,
    reflection_enabled,
    sub_questions_for,
    table_steps_for,
)
from packages.retrieval.query_transform.schemas import (
    PlanApproach,
    PlanStepKind,
    RetrievalPlan,
    RetrievalPlanStep,
)


def _step(step_id: str, *, depends_on=None, kind=PlanStepKind.RETRIEVE, table_id=None):
    return RetrievalPlanStep(
        id=step_id,
        kind=kind,
        question=f"question {step_id}",
        depends_on=depends_on or [],
        table_id=table_id,
    )


# ---------------------------------------------------------------------------
# Dependency waves
# ---------------------------------------------------------------------------


def test_independent_steps_share_one_wave():
    waves = hop_waves([_step("s1"), _step("s2"), _step("s3")])

    assert len(waves) == 1
    assert [s.id for s in waves[0]] == ["s1", "s2", "s3"]


def test_a_dependent_step_waits_for_its_input():
    """This is what second-degree querying looks like in practice."""
    waves = hop_waves([_step("s1"), _step("s2", depends_on=["s1"])])

    assert [[s.id for s in wave] for wave in waves] == [["s1"], ["s2"]]


def test_third_degree_chains_produce_three_waves():
    waves = hop_waves(
        [
            _step("s1"),
            _step("s2", depends_on=["s1"]),
            _step("s3", depends_on=["s2"]),
        ]
    )

    assert [[s.id for s in wave] for wave in waves] == [["s1"], ["s2"], ["s3"]]


def test_steps_declared_out_of_order_are_still_scheduled_correctly():
    waves = hop_waves([_step("s2", depends_on=["s1"]), _step("s1")])

    assert [[s.id for s in wave] for wave in waves] == [["s1"], ["s2"]]


def test_a_step_with_two_dependencies_waits_for_both():
    waves = hop_waves(
        [
            _step("s1"),
            _step("s2", depends_on=["s1"]),
            _step("s3", depends_on=["s1", "s2"]),
        ]
    )

    assert [[s.id for s in wave] for wave in waves] == [["s1"], ["s2"], ["s3"]]


def test_a_dependency_cycle_still_runs_its_steps():
    """Losing a step outright is worse than running it with partial evidence."""
    waves = hop_waves(
        [_step("s1", depends_on=["s2"]), _step("s2", depends_on=["s1"])]
    )

    assert [s.id for s in waves[-1]] == ["s1", "s2"]


def test_no_steps_means_no_waves():
    assert hop_waves([]) == []


# ---------------------------------------------------------------------------
# Splitting a wave into retrieval and table work
# ---------------------------------------------------------------------------


def test_only_retrieval_steps_become_sub_questions():
    """A table step handed to the retriever searches for a description of a sum."""
    wave = [
        _step("s1"),
        _step("s2", kind=PlanStepKind.TABLE_QUERY, table_id="tbl-1"),
    ]

    assert [sq.question for sq in sub_questions_for(wave)] == ["question s1"]


def test_table_steps_are_selected_by_kind_and_id():
    wave = [
        _step("s1"),
        _step("s2", kind=PlanStepKind.TABLE_QUERY, table_id="tbl-1"),
        # No table_id survived validation, so there is nothing to query.
        _step("s3", kind=PlanStepKind.TABLE_QUERY),
    ]

    assert [s.id for s in table_steps_for(wave)] == ["s2"]


def test_a_wave_may_be_entirely_table_work():
    wave = [_step("s1", kind=PlanStepKind.TABLE_QUERY, table_id="tbl-1")]

    assert sub_questions_for(wave) == []
    assert len(table_steps_for(wave)) == 1


# ---------------------------------------------------------------------------
# Budgets — deep mode as the same loop, turned up
# ---------------------------------------------------------------------------


@pytest.fixture
def base_config() -> DeepResearchRuntimeConfig:
    return DeepResearchRuntimeConfig(max_depth=3)


def _plan(approach: PlanApproach, max_hops: int = 5) -> RetrievalPlan:
    return RetrievalPlan(approach=approach, max_hops=max_hops, steps=[_step("s1")])


def test_no_plan_leaves_the_configured_budget_alone(base_config):
    assert budget_for(None, base_config) is base_config


def test_a_single_pass_gets_one_hop(base_config):
    assert budget_for(_plan(PlanApproach.SINGLE_PASS), base_config).max_depth == 1


def test_multi_step_gets_a_small_budget(base_config):
    assert budget_for(_plan(PlanApproach.MULTI_STEP), base_config).max_depth == 2


def test_table_first_gets_a_small_budget(base_config):
    assert budget_for(_plan(PlanApproach.TABLE_FIRST), base_config).max_depth == 2


def test_deep_keeps_the_deployment_budget(base_config):
    """A per-query planner must not be able to raise an operational ceiling."""
    assert budget_for(_plan(PlanApproach.DEEP, max_hops=5), base_config).max_depth == 3


def test_a_plan_asking_for_less_than_its_ceiling_is_honoured(base_config):
    plan = _plan(PlanApproach.MULTI_STEP, max_hops=1)

    assert budget_for(plan, base_config).max_depth == 1


def test_the_configured_budget_is_never_exceeded():
    """A deployment that allows one hop gets one hop, whatever the plan says."""
    tight = DeepResearchRuntimeConfig(max_depth=1)

    assert budget_for(_plan(PlanApproach.MULTI_STEP), tight).max_depth == 1


def test_budgeting_does_not_mutate_the_shared_config(base_config):
    """The orchestrator holds one config across concurrent queries."""
    budget_for(_plan(PlanApproach.SINGLE_PASS), base_config)

    assert base_config.max_depth == 3


# ---------------------------------------------------------------------------
# Reflection
# ---------------------------------------------------------------------------


def test_a_single_pass_skips_reflection():
    """With no second hop to inform, reflection is a call spent on nothing."""
    assert reflection_enabled(_plan(PlanApproach.SINGLE_PASS)) is False


def test_multi_step_reflects():
    assert reflection_enabled(_plan(PlanApproach.MULTI_STEP)) is True


def test_no_plan_reflects_as_it_always_did():
    assert reflection_enabled(None) is True
