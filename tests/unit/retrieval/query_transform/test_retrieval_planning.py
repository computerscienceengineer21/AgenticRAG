"""Tests for the grounded retrieval planner.

The planner is the one tool that reads real corpus content, so most of these tests
are about what it must refuse to believe: an invented table, a dangling dependency,
a plan that claims to be complex but contains one lookup.
"""

from __future__ import annotations

import json
from uuid import uuid4

import pytest

from packages.retrieval.query_transform.schemas import (
    PlanApproach,
    PlanStepKind,
    PresentationLayout,
    QueryTransformState,
    ToolConfig,
)
from packages.retrieval.query_transform.tools.retrieval_planning import (
    RetrievalPlanningTool,
)


@pytest.fixture
def digest() -> dict:
    """A digest of the shape the orchestrator serialises onto retrieval_context."""
    return {
        "chunk_previews": [
            {
                "chunk_id": "c1",
                "filename": "report.pdf",
                "page": 12,
                "content_type": "",
                "preview": "Fee revenue rose in FY25.",
            }
        ],
        "tables": [
            {
                "table_id": "tbl-fees",
                "caption": "Branch fees",
                "schema": "- branch (str)\n- fee (decimal)",
                "row_count": 120,
                "page": 4,
                "column_types": [["branch", "VARCHAR"], ["fee", "DOUBLE"]],
            }
        ],
        "document_types": ["annual_report"],
        "metadata_facets": {"section": ["Fees"]},
        "probe_chunk_count": 20,
    }


def _state(retrieval_context: dict | None) -> QueryTransformState:
    return QueryTransformState(
        original_query="which branch charges the most, and how does it compare to FY24?",
        working_query="which branch charges the most, and how does it compare to FY24?",
        request_id=uuid4(),
        retrieval_context=retrieval_context,
    )


def _tool(mock_llm, prompt_registry, prompt_renderer) -> RetrievalPlanningTool:
    return RetrievalPlanningTool(
        llm_client=mock_llm,
        prompt_registry=prompt_registry,
        prompt_renderer=prompt_renderer,
    )


# ---------------------------------------------------------------------------
# The prompt
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_the_prompt_shows_the_model_the_real_table_ids(
    mock_llm, prompt_registry, prompt_renderer, digest, tool_config
):
    tool = _tool(mock_llm, prompt_registry, prompt_renderer)

    await tool.execute(_state(digest), tool_config)

    assert "tbl-fees" in mock_llm.last_prompt
    assert "Branch fees" in mock_llm.last_prompt
    assert "Fee revenue rose in FY25." in mock_llm.last_prompt


# ---------------------------------------------------------------------------
# Degrading safely
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_no_digest_means_no_llm_call_and_a_single_pass_plan(
    mock_llm, prompt_registry, prompt_renderer, tool_config
):
    """Planning without evidence is what the rest of the pipeline already does."""
    state = _state(None)
    tool = _tool(mock_llm, prompt_registry, prompt_renderer)

    result = await tool.execute(state, tool_config)

    assert mock_llm.call_count == 0
    assert result.success
    assert result.metadata["reason"] == "no_evidence_digest"
    assert state.retrieval_plan.approach is PlanApproach.SINGLE_PASS
    assert len(state.retrieval_plan.steps) == 1


@pytest.mark.asyncio
async def test_an_empty_digest_is_treated_as_no_digest(
    mock_llm, prompt_registry, prompt_renderer, tool_config
):
    state = _state({"chunk_previews": [], "tables": [], "probe_chunk_count": 0})
    tool = _tool(mock_llm, prompt_registry, prompt_renderer)

    await tool.execute(state, tool_config)

    assert mock_llm.call_count == 0
    assert state.retrieval_plan.approach is PlanApproach.SINGLE_PASS


@pytest.mark.asyncio
async def test_a_failed_planning_call_falls_back_to_one_pass(
    mock_llm, prompt_registry, prompt_renderer, digest, tool_config
):
    """The query must still be answerable when the planner is unavailable."""

    async def _boom(*_args, **_kwargs):
        raise RuntimeError("model unreachable")

    mock_llm.complete_structured = _boom
    state = _state(digest)

    result = await _tool(mock_llm, prompt_registry, prompt_renderer).execute(
        state, tool_config
    )

    assert result.success is False
    assert result.metadata["reason"] == "llm_error"
    assert state.retrieval_plan.approach is PlanApproach.SINGLE_PASS
    assert state.retrieval_plan.steps[0].question == state.working_query


@pytest.mark.asyncio
async def test_a_plan_with_no_usable_steps_falls_back(
    mock_llm, prompt_registry, prompt_renderer, digest, tool_config
):
    mock_llm.set_default(json.dumps({"approach": "multi_step", "steps": [{"id": "s1"}]}))
    state = _state(digest)

    await _tool(mock_llm, prompt_registry, prompt_renderer).execute(state, tool_config)

    assert state.retrieval_plan.approach is PlanApproach.SINGLE_PASS
    assert len(state.retrieval_plan.steps) == 1


# ---------------------------------------------------------------------------
# Table safety — the invariant that matters most
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_a_table_step_naming_a_known_table_survives(
    mock_llm, prompt_registry, prompt_renderer, digest, tool_config
):
    mock_llm.set_default(
        json.dumps(
            {
                "approach": "table_first",
                "steps": [
                    {
                        "id": "s1",
                        "kind": "table_query",
                        "question": "which branch charges the most?",
                        "table_id": "tbl-fees",
                        "table_intent": "max fee by branch",
                    }
                ],
            }
        )
    )
    state = _state(digest)

    result = await _tool(mock_llm, prompt_registry, prompt_renderer).execute(
        state, tool_config
    )

    step = state.retrieval_plan.steps[0]
    assert step.kind is PlanStepKind.TABLE_QUERY
    assert step.table_id == "tbl-fees"
    assert step.table_intent == "max fee by branch"
    assert state.retrieval_plan.approach is PlanApproach.TABLE_FIRST
    assert result.metadata["demoted_table_steps"] == 0


@pytest.mark.asyncio
async def test_an_invented_table_id_is_demoted_to_plain_retrieval(
    mock_llm, prompt_registry, prompt_renderer, digest, tool_config
):
    """A SQL prompt handed a table that does not exist can only hallucinate."""
    mock_llm.set_default(
        json.dumps(
            {
                "approach": "table_first",
                "steps": [
                    {
                        "id": "s1",
                        "kind": "table_query",
                        "question": "which branch charges the most?",
                        "table_id": "tbl-does-not-exist",
                    }
                ],
            }
        )
    )
    state = _state(digest)

    result = await _tool(mock_llm, prompt_registry, prompt_renderer).execute(
        state, tool_config
    )

    step = state.retrieval_plan.steps[0]
    assert step.kind is PlanStepKind.RETRIEVE
    assert step.table_id is None
    assert result.metadata["demoted_table_steps"] == 1


@pytest.mark.asyncio
async def test_a_table_step_with_no_table_id_is_demoted(
    mock_llm, prompt_registry, prompt_renderer, digest, tool_config
):
    mock_llm.set_default(
        json.dumps(
            {
                "steps": [
                    {"id": "s1", "kind": "table_query", "question": "totals?"},
                    {"id": "s2", "kind": "retrieve", "question": "context?"},
                ]
            }
        )
    )
    state = _state(digest)

    await _tool(mock_llm, prompt_registry, prompt_renderer).execute(state, tool_config)

    assert state.retrieval_plan.steps[0].kind is PlanStepKind.RETRIEVE


# ---------------------------------------------------------------------------
# Plan shape
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_dependencies_are_kept_and_dangling_ones_dropped(
    mock_llm, prompt_registry, prompt_renderer, digest, tool_config
):
    """A dependency on a step that is not in the plan would block it forever."""
    mock_llm.set_default(
        json.dumps(
            {
                "approach": "multi_step",
                "steps": [
                    {"id": "s1", "kind": "retrieve", "question": "FY25 fees?"},
                    {
                        "id": "s2",
                        "kind": "retrieve",
                        "question": "FY24 fees?",
                        "depends_on": ["s1", "s99"],
                    },
                ],
            }
        )
    )
    state = _state(digest)

    await _tool(mock_llm, prompt_registry, prompt_renderer).execute(state, tool_config)

    assert state.retrieval_plan.steps[1].depends_on == ["s1"]


@pytest.mark.asyncio
async def test_a_self_dependency_is_dropped(
    mock_llm, prompt_registry, prompt_renderer, digest, tool_config
):
    mock_llm.set_default(
        json.dumps(
            {
                "steps": [
                    {"id": "s1", "kind": "retrieve", "question": "a?"},
                    {"id": "s2", "kind": "retrieve", "question": "b?", "depends_on": ["s2"]},
                ]
            }
        )
    )
    state = _state(digest)

    await _tool(mock_llm, prompt_registry, prompt_renderer).execute(state, tool_config)

    assert state.retrieval_plan.steps[1].depends_on == []


@pytest.mark.asyncio
async def test_step_count_is_capped(
    mock_llm, prompt_registry, prompt_renderer, digest
):
    mock_llm.set_default(
        json.dumps(
            {
                "approach": "deep",
                "steps": [
                    {"id": f"s{i}", "kind": "retrieve", "question": f"q{i}?"}
                    for i in range(20)
                ],
            }
        )
    )
    state = _state(digest)

    await _tool(mock_llm, prompt_registry, prompt_renderer).execute(
        state, ToolConfig(max_steps=3)  # type: ignore[call-arg]
    )

    assert len(state.retrieval_plan.steps) == 3


@pytest.mark.asyncio
async def test_a_one_step_plan_is_a_single_pass_whatever_it_claims(
    mock_llm, prompt_registry, prompt_renderer, digest, tool_config
):
    """Otherwise it would buy a reflection round for a plan with nothing to reflect on."""
    mock_llm.set_default(
        json.dumps(
            {
                "approach": "deep",
                "steps": [{"id": "s1", "kind": "retrieve", "question": "what are the fees?"}],
            }
        )
    )
    state = _state(digest)

    await _tool(mock_llm, prompt_registry, prompt_renderer).execute(state, tool_config)

    assert state.retrieval_plan.approach is PlanApproach.SINGLE_PASS


@pytest.mark.asyncio
async def test_max_hops_is_clamped(
    mock_llm, prompt_registry, prompt_renderer, digest, tool_config
):
    mock_llm.set_default(
        json.dumps(
            {
                "approach": "deep",
                "max_hops": 99,
                "steps": [
                    {"id": "s1", "kind": "retrieve", "question": "a?"},
                    {"id": "s2", "kind": "retrieve", "question": "b?"},
                ],
            }
        )
    )
    state = _state(digest)

    await _tool(mock_llm, prompt_registry, prompt_renderer).execute(state, tool_config)

    assert state.retrieval_plan.max_hops == 5


@pytest.mark.asyncio
async def test_an_unknown_approach_falls_back_to_single_pass(
    mock_llm, prompt_registry, prompt_renderer, digest, tool_config
):
    mock_llm.set_default(
        json.dumps(
            {
                "approach": "telepathy",
                "steps": [
                    {"id": "s1", "kind": "retrieve", "question": "a?"},
                    {"id": "s2", "kind": "retrieve", "question": "b?"},
                ],
            }
        )
    )
    state = _state(digest)

    await _tool(mock_llm, prompt_registry, prompt_renderer).execute(state, tool_config)

    assert state.retrieval_plan.approach is PlanApproach.SINGLE_PASS


# ---------------------------------------------------------------------------
# Presentation intent
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_presentation_intent_is_captured(
    mock_llm, prompt_registry, prompt_renderer, digest, tool_config
):
    mock_llm.set_default(
        json.dumps(
            {
                "approach": "multi_step",
                "steps": [
                    {"id": "s1", "kind": "retrieve", "question": "FY25?"},
                    {"id": "s2", "kind": "retrieve", "question": "FY24?"},
                ],
                "presentation": {
                    "eligible": True,
                    "layout": "comparison",
                    "requested_blocks": ["table", "bar"],
                    "rationale": "two years compared on the same measure",
                },
            }
        )
    )
    state = _state(digest)

    await _tool(mock_llm, prompt_registry, prompt_renderer).execute(state, tool_config)

    presentation = state.retrieval_plan.presentation
    assert presentation.eligible is True
    assert presentation.layout is PresentationLayout.COMPARISON
    assert presentation.requested_blocks == ["table", "bar"]


@pytest.mark.asyncio
async def test_eligible_prose_is_a_contradiction_and_resolves_to_ineligible(
    mock_llm, prompt_registry, prompt_renderer, digest, tool_config
):
    mock_llm.set_default(
        json.dumps(
            {
                "steps": [
                    {"id": "s1", "kind": "retrieve", "question": "a?"},
                    {"id": "s2", "kind": "retrieve", "question": "b?"},
                ],
                "presentation": {"eligible": True, "layout": "prose"},
            }
        )
    )
    state = _state(digest)

    await _tool(mock_llm, prompt_registry, prompt_renderer).execute(state, tool_config)

    assert state.retrieval_plan.presentation.eligible is False


@pytest.mark.asyncio
async def test_no_presentation_key_means_prose(
    mock_llm, prompt_registry, prompt_renderer, digest, tool_config
):
    mock_llm.set_default(
        json.dumps({"steps": [{"id": "s1", "kind": "retrieve", "question": "a?"}]})
    )
    state = _state(digest)

    await _tool(mock_llm, prompt_registry, prompt_renderer).execute(state, tool_config)

    assert state.retrieval_plan.presentation.eligible is False
    assert state.retrieval_plan.presentation.layout is PresentationLayout.PROSE


# ---------------------------------------------------------------------------
# Traceability
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_the_plan_is_recorded_on_the_transformation_trace(
    mock_llm, prompt_registry, prompt_renderer, digest, tool_config
):
    mock_llm.set_default(
        json.dumps(
            {
                "approach": "table_first",
                "answer_contract": "the highest-charging branch and the FY24 comparison",
                "steps": [
                    {
                        "id": "s1",
                        "kind": "table_query",
                        "question": "max fee?",
                        "table_id": "tbl-fees",
                    }
                ],
            }
        )
    )
    state = _state(digest)

    await _tool(mock_llm, prompt_registry, prompt_renderer).execute(state, tool_config)

    entry = next(t for t in state.transformations if t["tool"] == "retrieval_planning")
    assert entry["extra"]["approach"] == "table_first"
    assert entry["extra"]["table_ids"] == ["tbl-fees"]
    assert "retrieval_planning" in state.applied_tools
