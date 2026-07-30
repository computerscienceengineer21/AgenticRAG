"""Unit tests for deep research escalation from the orchestrator."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pytest

from packages.core.context import ExecutionContext
from packages.deep_research.config import DeepResearchRuntimeConfig
from packages.orchestration.decision_engine import DecisionEngine
from packages.orchestration.execution_plan import ExecutionMode, ExecutionPlan
from packages.orchestration.orchestrator import GlobalOrchestrator
from packages.orchestration.planner import PlannerAgent
from packages.orchestration.runtime_state import InMemoryStateStore
from packages.orchestration.workflow_context import WorkflowContext
from packages.shared.types import AgentInput, AgentResult, Chunk, GenerationResult, Query


def _generation(
    *,
    text: str = "an answer",
    citations: list[str] | None = None,
    **metadata: Any,
) -> GenerationResult:
    return GenerationResult(
        text=text,
        citations=["c-1"] if citations is None else citations,
        metadata=metadata,
    )


def _result(generation: GenerationResult, **metadata: Any) -> AgentResult:
    return AgentResult(success=True, data=generation, metadata=metadata)


class _FakeDeepAgent:
    """Stands in for DeepResearchAgent, recording what it was handed."""

    def __init__(self, result: AgentResult | None = None, raises: bool = False) -> None:
        self.config = DeepResearchRuntimeConfig()
        self.calls: list[AgentInput] = []
        self.raises = raises
        self._result = result or AgentResult(
            success=True,
            data=_generation(text="deep answer", confidence="high", missing_information=False),
            metadata={"deep_research": {"engaged": True, "hops_used": 3}},
        )

    async def execute(self, input_data: AgentInput, context: ExecutionContext) -> AgentResult:
        self.calls.append(input_data)
        if self.raises:
            raise RuntimeError("deep agent exploded")
        return self._result


def _orchestrator(deep_agent: _FakeDeepAgent | None = None) -> GlobalOrchestrator:
    orchestrator = GlobalOrchestrator(
        planner=PlannerAgent.__new__(PlannerAgent),
        decision_engine=DecisionEngine(),
        state_store=InMemoryStateStore(),
    )
    if deep_agent is not None:
        orchestrator.register_agent("DeepResearchAgent", deep_agent)
    return orchestrator


def _workflow(query: Query | None = None, chunks: list[Chunk] | None = None):
    workflow = WorkflowContext(query=query or Query(id="q-1", text="a question"))
    if chunks is not None:
        workflow.set_metadata("context_chunks", chunks)
    return workflow


# ---------------------------------------------------------------------------
# Trigger conditions
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "generation,expected",
    [
        (_generation(missing_information=True), "missing_information"),
        (_generation(confidence="low"), "low_confidence"),
        (_generation(confidence="LOW"), "low_confidence"),
        (_generation(confidence="high", citations=[]), "no_sources_cited"),
        (_generation(confidence="high"), None),
        (_generation(confidence="medium", missing_information=False), None),
    ],
)
def test_escalation_triggers(generation: GenerationResult, expected: str | None):
    assert GlobalOrchestrator._should_escalate(_result(generation)) == expected


def test_does_not_escalate_when_the_store_is_empty():
    """More hops cannot help an empty index."""
    generation = _generation(
        missing_information=True,
        confidence="low",
        citations=[],
        reason="empty_retrieval_store",
    )
    assert GlobalOrchestrator._should_escalate(_result(generation)) is None


def test_does_not_escalate_a_failed_result():
    failed = AgentResult(success=False, data=None, error="boom")
    assert GlobalOrchestrator._should_escalate(failed) is None


def test_does_not_escalate_when_data_is_missing():
    assert GlobalOrchestrator._should_escalate(AgentResult(success=True, data=None)) is None


# ---------------------------------------------------------------------------
# Escalation behaviour
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_healthy_answer_is_returned_untouched():
    deep = _FakeDeepAgent()
    orchestrator = _orchestrator(deep)
    original = _result(_generation(confidence="high"))

    result = await orchestrator._maybe_deep_research(original, _workflow(), ExecutionContext())

    assert result is original
    assert deep.calls == []


@pytest.mark.asyncio
async def test_escalation_replaces_the_answer_and_records_the_report():
    deep = _FakeDeepAgent()
    orchestrator = _orchestrator(deep)
    original = _result(
        _generation(text="weak answer", missing_information=True),
        execution_debug={"retrieved_chunks": [{"id": "c-1"}]},
    )

    result = await orchestrator._maybe_deep_research(original, _workflow(), ExecutionContext())

    assert result.data.text == "deep answer"
    debug = result.metadata["execution_debug"]
    assert debug["deep_research"] == {"engaged": True, "hops_used": 3}
    # The normal pass's debug detail survives the merge.
    assert debug["retrieved_chunks"] == [{"id": "c-1"}]


@pytest.mark.asyncio
async def test_seed_chunks_and_trigger_reason_are_handed_to_the_agent():
    deep = _FakeDeepAgent()
    orchestrator = _orchestrator(deep)
    chunks = [Chunk(id="c-1", content="text", document_id="d-1", chunk_index=0)]
    query = Query(
        id="q-1",
        text="a question",
        parameters={"response_style": "comprehensive"},
        metadata={"retrieval_strategy": "sparse"},
    )

    await orchestrator._maybe_deep_research(
        _result(_generation(missing_information=True)),
        _workflow(query=query, chunks=chunks),
        ExecutionContext(),
    )

    payload = deep.calls[0].data
    assert payload["seed_chunks"] == chunks
    assert payload["trigger_reason"] == "missing_information"
    assert payload["response_style"] == "comprehensive"
    assert payload["retrieval_strategy"] == "sparse"


@pytest.mark.asyncio
async def test_deep_agent_failure_falls_back_to_the_original_answer():
    deep = _FakeDeepAgent(raises=True)
    orchestrator = _orchestrator(deep)
    original = _result(_generation(text="weak answer", missing_information=True))

    result = await orchestrator._maybe_deep_research(original, _workflow(), ExecutionContext())

    assert result is original
    assert result.data.text == "weak answer"


@pytest.mark.asyncio
async def test_unsuccessful_deep_result_falls_back_to_the_original_answer():
    deep = _FakeDeepAgent(result=AgentResult(success=False, data=None, error="no luck"))
    orchestrator = _orchestrator(deep)
    original = _result(_generation(text="weak answer", missing_information=True))

    result = await orchestrator._maybe_deep_research(original, _workflow(), ExecutionContext())

    assert result is original


@pytest.mark.asyncio
async def test_unregistered_agent_is_not_fatal():
    orchestrator = _orchestrator(None)
    original = _result(_generation(missing_information=True))

    result = await orchestrator._maybe_deep_research(original, _workflow(), ExecutionContext())

    assert result is original


@pytest.mark.asyncio
async def test_request_can_disable_escalation():
    deep = _FakeDeepAgent()
    orchestrator = _orchestrator(deep)
    query = Query(id="q-1", text="a question", parameters={"deep_research": {"enabled": False}})

    result = await orchestrator._maybe_deep_research(
        _result(_generation(missing_information=True)),
        _workflow(query=query),
        ExecutionContext(),
    )

    assert deep.calls == []
    assert result.data.text == "an answer"


@pytest.mark.asyncio
async def test_force_escalates_a_perfectly_healthy_answer():
    """The playground's "Always" mode bypasses the trigger checks."""
    deep = _FakeDeepAgent()
    orchestrator = _orchestrator(deep)
    query = Query(
        id="q-1",
        text="a question",
        parameters={"deep_research": {"force": True}},
    )
    # An answer that would never escalate on its own.
    healthy = _result(_generation(confidence="high", missing_information=False))

    result = await orchestrator._maybe_deep_research(
        healthy, _workflow(query=query), ExecutionContext()
    )

    assert len(deep.calls) == 1
    assert deep.calls[0].data["trigger_reason"] == "forced_by_user"
    assert result.data.text == "deep answer"


@pytest.mark.asyncio
async def test_force_cannot_override_the_kill_switch():
    """`enabled: false` still wins so the feature can be turned off globally."""
    deep = _FakeDeepAgent()
    orchestrator = _orchestrator(deep)
    query = Query(
        id="q-1",
        text="a question",
        parameters={"deep_research": {"force": True, "enabled": False}},
    )

    result = await orchestrator._maybe_deep_research(
        _result(_generation(missing_information=True)),
        _workflow(query=query),
        ExecutionContext(),
    )

    assert deep.calls == []
    assert result.data.text == "an answer"


@pytest.mark.asyncio
async def test_auto_mode_still_leaves_a_healthy_answer_alone():
    """Absence of `force` must not change the default behaviour."""
    deep = _FakeDeepAgent()
    orchestrator = _orchestrator(deep)
    query = Query(id="q-1", text="a question", parameters={"deep_research": {"force": False}})

    result = await orchestrator._maybe_deep_research(
        _result(_generation(confidence="high")),
        _workflow(query=query),
        ExecutionContext(),
    )

    assert deep.calls == []
    assert result.data.text == "an answer"


@pytest.mark.asyncio
async def test_forced_escalation_is_labelled_in_the_stream():
    events: list[dict[str, Any]] = []

    async def listener(event: dict[str, Any]) -> None:
        events.append(event)

    orchestrator = _orchestrator(_FakeDeepAgent())
    context = ExecutionContext()
    context.metadata["step_listener"] = listener
    query = Query(id="q-1", text="a question", parameters={"deep_research": {"force": True}})

    await orchestrator._maybe_deep_research(
        _result(_generation(confidence="high")), _workflow(query=query), context
    )

    assert "requested" in events[0]["detail"].lower()


@pytest.mark.asyncio
async def test_request_overrides_are_clamped_and_passed_per_request():
    """Budgets travel in the payload — the shared agent is never mutated."""
    deep = _FakeDeepAgent()
    orchestrator = _orchestrator(deep)
    query = Query(
        id="q-1",
        text="a question",
        parameters={"deep_research": {"max_depth": 99, "breadth": 2}},
    )

    await orchestrator._maybe_deep_research(
        _result(_generation(missing_information=True)),
        _workflow(query=query),
        ExecutionContext(),
    )

    run_config = deep.calls[0].data["config"]
    assert run_config.max_depth == 10  # HARD_DEPTH_CAP
    assert run_config.breadth == 2
    # Concurrent queries must not see each other's budgets.
    assert deep.config.max_depth == DeepResearchRuntimeConfig().max_depth


@pytest.mark.asyncio
async def test_escalation_is_streamed_to_the_step_listener():
    events: list[dict[str, Any]] = []

    async def listener(event: dict[str, Any]) -> None:
        events.append(event)

    orchestrator = _orchestrator(_FakeDeepAgent())
    context = ExecutionContext()
    context.metadata["step_listener"] = listener

    await orchestrator._maybe_deep_research(
        _result(_generation(missing_information=True)),
        _workflow(),
        context,
    )

    assert [e["type"] for e in events] == ["step_start", "step_complete"]
    assert events[0]["step_id"] == "deep-engaged"
    assert events[0]["label"] == "Deep research engaged"
    # The user is told why it fired.
    assert "did not cover" in events[0]["detail"]
    assert events[1]["success"] is True


# ---------------------------------------------------------------------------
# "Deep only" mode — answer with deep research, skip the single pass
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "overrides,expected",
    [
        ({}, "auto"),
        ({"force": False}, "auto"),
        ({"force": True}, "always"),  # legacy spelling still honoured
        ({"mode": "auto"}, "auto"),
        ({"mode": "always"}, "always"),
        ({"mode": "only"}, "only"),
        ({"mode": "ONLY"}, "only"),
        ({"mode": "nonsense"}, "auto"),
        ({"mode": "only", "force": True}, "only"),  # explicit mode wins
    ],
)
def test_deep_research_mode_resolution(overrides: dict[str, Any], expected: str):
    query = Query(id="q-1", text="a question", parameters={"deep_research": overrides})
    assert GlobalOrchestrator._deep_research_mode(query) == expected


class _SpyPlanner:
    """Records which kind of plan the orchestrator asked for."""

    def __init__(self) -> None:
        self.full_plan_calls = 0
        self.seed_plan_calls = 0

    async def build_execution_plan(self, query, workflow_context, context):
        self.full_plan_calls += 1
        return ExecutionPlan(execution_mode=ExecutionMode.ASYNC)

    async def build_seed_retrieval_plan(self, query, workflow_context, context):
        self.seed_plan_calls += 1
        plan = ExecutionPlan(execution_mode=ExecutionMode.ASYNC)
        plan.metadata["seed_retrieval_only"] = True
        return plan


def _deep_only_setup(
    deep_agent: _FakeDeepAgent | None,
    *,
    seed_chunks: list[Chunk] | None = None,
) -> tuple[GlobalOrchestrator, _SpyPlanner]:
    """Orchestrator with a planner spy and a stubbed plan executor."""
    planner = _SpyPlanner()
    orchestrator = GlobalOrchestrator(
        planner=planner,
        decision_engine=DecisionEngine(),
        state_store=InMemoryStateStore(),
    )
    if deep_agent is not None:
        orchestrator.register_agent("DeepResearchAgent", deep_agent)

    async def fake_execute_plan(plan, workflow_context, context):
        if plan.metadata.get("seed_retrieval_only"):
            # Retrieval-shaped result: carries .chunks, no generated answer.
            return AgentResult(
                success=True,
                data=SimpleNamespace(chunks=list(seed_chunks or [])),
                metadata={},
            )
        return _result(_generation(text="normal answer", confidence="high"))

    orchestrator._execute_plan = fake_execute_plan  # type: ignore[method-assign]
    return orchestrator, planner


def _deep_only_query(**extra: Any) -> Query:
    return Query(
        id="q-1",
        text="a question",
        parameters={"deep_research": {"mode": "only", **extra}},
    )


@pytest.mark.asyncio
async def test_deep_only_never_builds_the_full_plan():
    """The whole point of the mode: no query transform, no generation step."""
    deep = _FakeDeepAgent()
    orchestrator, planner = _deep_only_setup(deep)

    result = await orchestrator.execute_query(_deep_only_query(), ExecutionContext())

    assert planner.seed_plan_calls == 1
    assert planner.full_plan_calls == 0
    assert len(deep.calls) == 1
    assert result.data.text == "deep answer"


@pytest.mark.asyncio
async def test_deep_only_seeds_the_agent_with_the_retrieved_chunks():
    """Guards the wiring: the normal path only sets context_chunks while
    building the GenerationAgent step, which this plan does not have."""
    chunks = [Chunk(id="c-1", content="text", document_id="d-1", chunk_index=0)]
    deep = _FakeDeepAgent()
    orchestrator, _ = _deep_only_setup(deep, seed_chunks=chunks)

    await orchestrator.execute_query(_deep_only_query(), ExecutionContext())

    payload = deep.calls[0].data
    assert payload["seed_chunks"] == chunks
    assert payload["trigger_reason"] == "deep_only_requested"


@pytest.mark.asyncio
async def test_deep_only_falls_back_to_the_normal_pipeline_when_deep_fails():
    deep = _FakeDeepAgent(raises=True)
    orchestrator, planner = _deep_only_setup(deep)

    result = await orchestrator.execute_query(_deep_only_query(), ExecutionContext())

    assert len(deep.calls) == 1
    assert planner.full_plan_calls == 1  # fell back
    assert result.data.text == "normal answer"


@pytest.mark.asyncio
async def test_deep_only_falls_back_when_the_kill_switch_is_off():
    """`enabled: False` must win over the mode, without wasting a seed retrieval."""
    deep = _FakeDeepAgent()
    orchestrator, planner = _deep_only_setup(deep)

    result = await orchestrator.execute_query(
        _deep_only_query(enabled=False), ExecutionContext()
    )

    assert deep.calls == []
    assert planner.seed_plan_calls == 0
    assert planner.full_plan_calls == 1
    assert result.data.text == "normal answer"


@pytest.mark.asyncio
async def test_deep_only_falls_back_when_the_agent_is_not_registered():
    orchestrator, planner = _deep_only_setup(None)

    result = await orchestrator.execute_query(_deep_only_query(), ExecutionContext())

    assert planner.seed_plan_calls == 0
    assert planner.full_plan_calls == 1
    assert result.data.text == "normal answer"


@pytest.mark.asyncio
async def test_auto_mode_still_runs_the_full_plan_first():
    """The escalation path is unchanged: auto needs an answer to judge."""
    deep = _FakeDeepAgent()
    orchestrator, planner = _deep_only_setup(deep)
    query = Query(id="q-1", text="a question", parameters={})

    result = await orchestrator.execute_query(query, ExecutionContext())

    assert planner.full_plan_calls == 1
    assert planner.seed_plan_calls == 0
    # The stubbed normal answer is healthy, so deep research never fires.
    assert deep.calls == []
    assert result.data.text == "normal answer"
