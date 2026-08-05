"""Unit tests for the deep research loop and its termination guarantees."""

from __future__ import annotations

import json
from typing import Any

import pytest

from packages.core.context import ExecutionContext
from packages.deep_research.agent import DeepResearchAgent
from packages.deep_research.config import DeepResearchRuntimeConfig
from packages.deep_research.schemas import HARD_DEPTH_CAP
from packages.retrieval.query_transform.llm.base import BaseLLMClient, LLMResponse
from packages.retrieval.query_transform.schemas import LLMProviderConfig
from packages.retrieval.reranking_agent import ReRankingAgent
from packages.retrieval.retrieval_agent import RetrievalAgent
from packages.shared.types import (
    AgentInput,
    AgentResult,
    Chunk,
    GenerationResult,
    Query,
    RetrievalResult,
)

_LLM_CONFIG = LLMProviderConfig(provider="stub", model="stub-model", temperature=0.0)


def _chunk(chunk_id: str, content: str = "some passage text") -> Chunk:
    return Chunk(id=chunk_id, content=content, document_id="doc-1", chunk_index=0)


class _StubLLMClient(BaseLLMClient):
    """Returns scripted JSON, dispatched on which stage is calling.

    Goes through the real ``complete_structured`` so JSON parsing and schema
    validation are exercised rather than stubbed out.
    """

    def __init__(
        self,
        *,
        plan_responses: list[dict[str, Any]] | None = None,
        reflection: dict[str, Any] | None = None,
        synthesis: dict[str, Any] | None = None,
        default_plan: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(_LLM_CONFIG)
        self.plan_responses = list(plan_responses or [])
        self.default_plan = default_plan
        self.reflection = reflection or {
            "sufficient": False,
            "known_facts": [],
            "remaining_gaps": [],
        }
        self.synthesis = synthesis or {
            "answer": "derived answer",
            "confidence": "high",
            "missing_information": False,
            "derivation": "12.5 - 9.0 = 3.5",
            "source_chunks": [],
        }
        self.plan_calls = 0
        self.reflect_calls = 0
        self.synthesis_calls = 0

    async def complete(
        self,
        prompt: str,
        system_prompt: str | None = None,
        **kwargs: Any,
    ) -> LLMResponse:
        system = system_prompt or ""
        if "planner" in system:
            self.plan_calls += 1
            if self.plan_responses:
                payload = self.plan_responses.pop(0)
            elif self.default_plan is not None:
                # Suffix each question so a repeating stub planner exercises the
                # budget guards rather than tripping the repeated-question guard.
                payload = {
                    **self.default_plan,
                    "sub_questions": [
                        {**sq, "question": f"{sq['question']} (round {self.plan_calls})"}
                        for sq in self.default_plan.get("sub_questions", [])
                    ],
                }
            else:
                payload = {"sufficient": True, "reasoning": "done", "sub_questions": []}
        elif "audit" in system:
            self.reflect_calls += 1
            payload = self.reflection
        else:
            self.synthesis_calls += 1
            payload = self.synthesis
        return LLMResponse(content=json.dumps(payload), model="stub-model")


class _FakeRetrievalAgent(RetrievalAgent):
    """Returns a scripted chunk set for every sub-question."""

    def __init__(self, chunk_sets: list[list[Chunk]], repeat_last: bool = True) -> None:
        super().__init__(*self._registries())
        self.chunk_sets = list(chunk_sets)
        self.repeat_last = repeat_last
        self.queries: list[str] = []

    @staticmethod
    def _registries():
        from packages.core.registry import StrategyRegistry, ToolRegistry

        return StrategyRegistry(), ToolRegistry(), None

    async def execute(
        self,
        input_data: AgentInput,
        context: ExecutionContext,
    ) -> AgentResult:
        self.queries.append(input_data.data.text)
        if self.chunk_sets:
            chunks = (
                self.chunk_sets.pop(0)
                if len(self.chunk_sets) > 1 or not self.repeat_last
                else self.chunk_sets[0]
            )
        else:
            chunks = []
        return AgentResult(
            success=True,
            data=RetrievalResult(chunks=list(chunks), scores=[1.0] * len(chunks)),
        )


class _FakeReRankingAgent(ReRankingAgent):
    """Passes results through untouched."""

    def __init__(self) -> None:
        from packages.core.registry import StrategyRegistry, ToolRegistry

        super().__init__(StrategyRegistry(), ToolRegistry(), None)

    async def rerank(self, retrieval_result, strategy="cross_encoder", context=None):
        return retrieval_result


def _build_agent(
    llm: _StubLLMClient,
    retrieval: _FakeRetrievalAgent,
    config: DeepResearchRuntimeConfig | None = None,
) -> DeepResearchAgent:
    return DeepResearchAgent(
        retrieval_agent=retrieval,
        reranking_agent=_FakeReRankingAgent(),
        llm_config=_LLM_CONFIG,
        config=config or DeepResearchRuntimeConfig(),
        llm_client=llm,
    )


def _payload(**overrides: Any) -> dict[str, Any]:
    base = {
        "query": Query(id="q-1", text="What is the change in revenue?"),
        "seed_chunks": [],
        "trigger_reason": "missing_information",
        "response_style": "concise",
        "retrieval_strategy": "hybrid",
    }
    base.update(overrides)
    return base


# ---------------------------------------------------------------------------
# Configuration bounds
# ---------------------------------------------------------------------------


def test_max_depth_is_clamped_to_the_hard_cap():
    """A misconfigured depth can never exceed the absolute ceiling."""
    assert DeepResearchRuntimeConfig(max_depth=50).max_depth == HARD_DEPTH_CAP
    assert DeepResearchRuntimeConfig(max_depth=0).max_depth == 1
    assert DeepResearchRuntimeConfig(max_depth=3).max_depth == 3


def test_overrides_are_applied_and_reclamped():
    base = DeepResearchRuntimeConfig()
    merged = base.merged_with({"max_depth": 99, "breadth": 2, "unknown": 5, "time_budget_s": None})
    assert merged.max_depth == HARD_DEPTH_CAP
    assert merged.breadth == 2
    assert merged.time_budget_s == base.time_budget_s
    # The original is untouched.
    assert base.max_depth == 3


def test_malformed_override_is_ignored_not_raised():
    merged = DeepResearchRuntimeConfig().merged_with({"max_depth": "not-a-number"})
    assert merged.max_depth == 3


# ---------------------------------------------------------------------------
# Loop termination
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_hop_budget_terminates_a_planner_that_never_stops():
    """A planner stuck in "not sufficient" must still terminate and answer."""
    llm = _StubLLMClient(
        default_plan={
            "sufficient": False,
            "reasoning": "keep going",
            "sub_questions": [
                {"question": f"sub question {i}", "reason": "needed"} for i in range(5)
            ],
        },
    )
    # Every hop returns a fresh chunk so stagnation never fires.
    retrieval = _FakeRetrievalAgent(
        [[_chunk(f"c-{i}-{j}") for j in range(2)] for i in range(60)],
        repeat_last=False,
    )
    config = DeepResearchRuntimeConfig(max_depth=10, max_total_hops=7, breadth=3)
    agent = _build_agent(llm, retrieval, config)

    result = await agent.execute(AgentInput(data=_payload()), ExecutionContext())

    assert result.success
    report = result.metadata["deep_research"]
    assert report["hops_used"] <= 7
    assert report["stopped_because"] == "hop_budget_exhausted"
    # It still produced an answer rather than giving up.
    assert isinstance(result.data, GenerationResult)
    assert result.data.text == "derived answer"


@pytest.mark.asyncio
async def test_stops_when_hops_stop_adding_new_evidence():
    """Hops that keep returning already-seen chunks end the run."""
    repeated = [_chunk("c-1"), _chunk("c-2")]
    llm = _StubLLMClient(
        default_plan={
            "sufficient": False,
            "reasoning": "keep going",
            "sub_questions": [{"question": "sub question", "reason": "needed"}],
        },
    )
    retrieval = _FakeRetrievalAgent([repeated], repeat_last=True)
    config = DeepResearchRuntimeConfig(max_depth=10, max_total_hops=20, stagnation_hops=2)
    agent = _build_agent(llm, retrieval, config)

    result = await agent.execute(
        AgentInput(data=_payload(seed_chunks=repeated)), ExecutionContext()
    )

    report = result.metadata["deep_research"]
    assert report["stopped_because"] == "no_new_evidence"
    # Stopped after the stagnation threshold rather than running to max_depth.
    assert report["depth_reached"] == config.stagnation_hops


@pytest.mark.asyncio
async def test_a_planner_that_only_repeats_itself_is_stopped():
    """The repeated-question guard prevents re-retrieving the same sub-question."""
    llm = _StubLLMClient(
        plan_responses=[
            {"sufficient": False, "sub_questions": [{"question": "same q", "reason": "r"}]},
            {"sufficient": False, "sub_questions": [{"question": "same q", "reason": "r"}]},
        ],
    )
    retrieval = _FakeRetrievalAgent([[_chunk("c-1")], [_chunk("c-2")]], repeat_last=False)
    agent = _build_agent(llm, retrieval)

    result = await agent.execute(AgentInput(data=_payload()), ExecutionContext())

    report = result.metadata["deep_research"]
    assert report["stopped_because"] == "planner_repeated_sub_questions"
    # The repeat was never retrieved a second time.
    assert retrieval.queries == ["same q"]


@pytest.mark.asyncio
async def test_stops_early_when_reflection_reports_sufficient():
    llm = _StubLLMClient(
        default_plan={
            "sufficient": False,
            "reasoning": "one lookup",
            "sub_questions": [{"question": "what was revenue in 2024?", "reason": "input"}],
        },
        reflection={
            "sufficient": True,
            "known_facts": ["2024 revenue was 12.5"],
            "remaining_gaps": [],
        },
    )
    retrieval = _FakeRetrievalAgent([[_chunk("c-1")], [_chunk("c-2")]], repeat_last=False)
    agent = _build_agent(llm, retrieval)

    result = await agent.execute(AgentInput(data=_payload()), ExecutionContext())

    report = result.metadata["deep_research"]
    assert report["stopped_because"] == "evidence_sufficient"
    assert report["depth_reached"] == 1
    assert report["known_facts"] == ["2024 revenue was 12.5"]


@pytest.mark.asyncio
async def test_planner_reporting_sufficient_skips_retrieval_entirely():
    llm = _StubLLMClient(plan_responses=[{"sufficient": True, "sub_questions": []}])
    retrieval = _FakeRetrievalAgent([[_chunk("c-1")]])
    agent = _build_agent(llm, retrieval)

    result = await agent.execute(
        AgentInput(data=_payload(seed_chunks=[_chunk("seed-1")])), ExecutionContext()
    )

    report = result.metadata["deep_research"]
    assert report["stopped_because"] == "planner_reported_sufficient"
    assert report["hops_used"] == 0
    assert retrieval.queries == []


# ---------------------------------------------------------------------------
# Evidence and synthesis
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_payload_config_overrides_the_agents_default():
    """Per-request budgets govern the run without touching the shared instance."""
    llm = _StubLLMClient(
        default_plan={
            "sufficient": False,
            "reasoning": "keep going",
            "sub_questions": [{"question": "sub question", "reason": "needed"}],
        },
    )
    retrieval = _FakeRetrievalAgent([[_chunk(f"c-{i}")] for i in range(30)], repeat_last=False)
    agent = _build_agent(llm, retrieval, DeepResearchRuntimeConfig(max_depth=8))

    tight = DeepResearchRuntimeConfig(max_depth=2, max_total_hops=20)
    result = await agent.execute(AgentInput(data=_payload(config=tight)), ExecutionContext())

    assert result.metadata["deep_research"]["depth_reached"] == 2
    # The agent's own default is untouched for the next caller.
    assert agent.config.max_depth == 8


@pytest.mark.asyncio
async def test_seed_chunks_are_reused_instead_of_re_retrieved():
    llm = _StubLLMClient(plan_responses=[{"sufficient": True, "sub_questions": []}])
    agent = _build_agent(llm, _FakeRetrievalAgent([]))

    seed = [_chunk("seed-1"), _chunk("seed-2")]
    result = await agent.execute(AgentInput(data=_payload(seed_chunks=seed)), ExecutionContext())

    assert result.metadata["deep_research"]["evidence_chunks"] == 2


@pytest.mark.asyncio
async def test_evidence_pool_is_capped():
    llm = _StubLLMClient(plan_responses=[{"sufficient": True, "sub_questions": []}])
    config = DeepResearchRuntimeConfig(max_evidence_chunks=3)
    agent = _build_agent(llm, _FakeRetrievalAgent([]), config)

    seed = [_chunk(f"seed-{i}") for i in range(10)]
    result = await agent.execute(AgentInput(data=_payload(seed_chunks=seed)), ExecutionContext())

    assert result.metadata["deep_research"]["evidence_chunks"] == 3


@pytest.mark.asyncio
async def test_synthesis_result_matches_the_normal_generation_shape():
    """Downstream response builders must need no special-casing."""
    llm = _StubLLMClient(
        plan_responses=[{"sufficient": True, "sub_questions": []}],
        synthesis={
            "answer": "Revenue grew by 3.5.",
            "confidence": "high",
            "missing_information": False,
            "derivation": "12.5 - 9.0 = 3.5",
            "source_chunks": ["c-1"],
        },
    )
    agent = _build_agent(llm, _FakeRetrievalAgent([]))

    result = await agent.execute(
        AgentInput(data=_payload(seed_chunks=[_chunk("c-1")])), ExecutionContext()
    )

    generation = result.data
    assert isinstance(generation, GenerationResult)
    assert generation.text == "Revenue grew by 3.5."
    meta = generation.metadata
    assert meta["confidence"] == "high"
    assert meta["missing_information"] is False
    assert meta["derivation"] == "12.5 - 9.0 = 3.5"
    assert meta["strategy"] == "deep_research"
    assert isinstance(meta["citations"], list)
    assert generation.citations == ["c-1"]


@pytest.mark.asyncio
async def test_no_evidence_produces_a_grounded_refusal():
    llm = _StubLLMClient(plan_responses=[{"sufficient": True, "sub_questions": []}])
    agent = _build_agent(llm, _FakeRetrievalAgent([]))

    result = await agent.execute(AgentInput(data=_payload()), ExecutionContext())

    assert result.success
    assert result.data.metadata["missing_information"] is True
    assert result.data.metadata["confidence"] == "low"
    assert llm.synthesis_calls == 0


# ---------------------------------------------------------------------------
# Degradation
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_planning_failure_falls_through_to_synthesis():
    class _BrokenPlanner(_StubLLMClient):
        async def complete(self, prompt, system_prompt=None, **kwargs):
            if "planner" in (system_prompt or ""):
                raise RuntimeError("llm unavailable")
            return await super().complete(prompt, system_prompt=system_prompt, **kwargs)

    llm = _BrokenPlanner()
    agent = _build_agent(llm, _FakeRetrievalAgent([]))

    result = await agent.execute(
        AgentInput(data=_payload(seed_chunks=[_chunk("c-1")])), ExecutionContext()
    )

    assert result.success
    assert result.metadata["deep_research"]["stopped_because"] == (
        "planner_proposed_no_sub_questions"
    )
    assert result.data.text == "derived answer"


@pytest.mark.asyncio
async def test_a_failing_sub_question_does_not_abort_the_run():
    class _FlakyRetrieval(_FakeRetrievalAgent):
        async def execute(self, input_data, context):
            self.queries.append(input_data.data.text)
            if "boom" in input_data.data.text:
                raise RuntimeError("retrieval exploded")
            return AgentResult(
                success=True, data=RetrievalResult(chunks=[_chunk("c-9")], scores=[1.0])
            )

    llm = _StubLLMClient(
        plan_responses=[
            {
                "sufficient": False,
                "sub_questions": [
                    {"question": "boom question", "reason": "r"},
                    {"question": "good question", "reason": "r"},
                ],
            },
            {"sufficient": True, "sub_questions": []},
        ],
    )
    agent = _build_agent(llm, _FlakyRetrieval([]))

    result = await agent.execute(AgentInput(data=_payload()), ExecutionContext())

    assert result.success
    hops = result.metadata["deep_research"]["sub_questions"]
    assert len(hops) == 2
    assert hops[0]["error"] is not None
    assert hops[1]["error"] is None


@pytest.mark.asyncio
async def test_rejects_a_payload_without_a_query():
    agent = _build_agent(_StubLLMClient(), _FakeRetrievalAgent([]))
    result = await agent._execute_internal(
        AgentInput(data={"query": "a string"}), ExecutionContext(), None
    )
    assert not result.success
    assert "Query" in (result.error or "")


# ---------------------------------------------------------------------------
# UI streaming
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_every_hop_is_streamed_to_the_step_listener():
    events: list[dict[str, Any]] = []

    async def listener(event: dict[str, Any]) -> None:
        events.append(event)

    llm = _StubLLMClient(
        plan_responses=[
            {
                "sufficient": False,
                "sub_questions": [
                    {"question": "what was revenue in 2024?", "reason": "first input"},
                    {"question": "what was revenue in 2023?", "reason": "second input"},
                ],
            },
            {"sufficient": True, "sub_questions": []},
        ],
    )
    retrieval = _FakeRetrievalAgent(
        [[_chunk("c-1")], [_chunk("c-2")], [_chunk("c-3")]], repeat_last=False
    )
    agent = _build_agent(llm, retrieval)

    context = ExecutionContext()
    context.metadata["step_listener"] = listener
    await agent.execute(AgentInput(data=_payload()), context)

    starts = [e for e in events if e["type"] == "step_start"]
    completes = [e for e in events if e["type"] == "step_complete"]

    # Two hops plus the synthesis step, each with a start and a completion.
    assert len(starts) == 3
    assert len(completes) == 3
    assert all(e["agent_name"] == "DeepResearchAgent" for e in events)

    hop_starts = [e for e in starts if e.get("depth") == 1]
    assert len(hop_starts) == 2
    assert hop_starts[0]["label"] == "Hop 1 · what was revenue in 2024?"
    assert hop_starts[0]["detail"] == "first input"
    # Sibling hops must have distinct ids so the UI keeps them on separate rows.
    assert len({e["step_id"] for e in hop_starts}) == 2

    synthesis = [e for e in starts if e["step_id"] == "deep-synthesis"]
    assert len(synthesis) == 1


@pytest.mark.asyncio
async def test_a_broken_listener_never_breaks_the_run():
    async def listener(event: dict[str, Any]) -> None:
        raise RuntimeError("listener exploded")

    llm = _StubLLMClient(plan_responses=[{"sufficient": True, "sub_questions": []}])
    agent = _build_agent(llm, _FakeRetrievalAgent([]))

    context = ExecutionContext()
    context.metadata["step_listener"] = listener
    result = await agent.execute(AgentInput(data=_payload(seed_chunks=[_chunk("c-1")])), context)

    assert result.success


@pytest.mark.asyncio
async def test_sub_queries_inherit_corpus_scoping_from_the_original_query():
    llm = _StubLLMClient(
        plan_responses=[
            {"sufficient": False, "sub_questions": [{"question": "sub q", "reason": "r"}]},
            {"sufficient": True, "sub_questions": []},
        ],
    )

    captured: list[Query] = []

    class _CapturingRetrieval(_FakeRetrievalAgent):
        async def execute(self, input_data, context):
            captured.append(input_data.data)
            return await super().execute(input_data, context)

    retrieval = _CapturingRetrieval([[_chunk("c-1")], [_chunk("c-2")]], repeat_last=False)
    agent = _build_agent(llm, retrieval)

    original = Query(
        id="q-1",
        text="original",
        metadata={"corpus_id": "corpus-7", "metadata_filters": {"document_id": "doc-9"}},
    )
    await agent.execute(AgentInput(data=_payload(query=original)), ExecutionContext())

    assert captured
    assert captured[0].metadata["corpus_id"] == "corpus-7"
    assert captured[0].metadata["metadata_filters"] == {"document_id": "doc-9"}
    assert captured[0].text == "sub q"
    assert captured[0].id != original.id


# ---------------------------------------------------------------------------
# Derivation citations
# ---------------------------------------------------------------------------


def test_derivation_chunk_ids_are_rewritten_as_source_locators():
    """The derivation is shown to the user, so it is held to the answer's standard.

    It was previously passed through raw, so the working rendered as a row of
    opaque UUIDs that no reader could check against the source.
    """
    from packages.deep_research.agent import DeepResearchAgent
    from packages.retrieval.query_transform.schemas import LLMProviderConfig
    from packages.shared.types import Chunk

    agent = DeepResearchAgent.__new__(DeepResearchAgent)
    agent._llm_config = LLMProviderConfig(provider="ollama", model="test")
    from packages.generation.strategies.generation import StructuredGeneration

    agent._fmt = StructuredGeneration(config={"model": "test"})

    evidence = [
        Chunk(
            id="86b322f9-2e16-4395-bfd8-0bab3097ab46",
            content="CSR Committee membership.",
            document_id="doc-1",
            chunk_index=0,
            metadata={
                "filename": "icici-bank-ar-2025-boards-report.pdf",
                "page_start": 13,
                "page_end": 13,
            },
        )
    ]

    derivation = (
        "Pradeep Kumar Sinha: Chairperson of CSR Committee "
        "[86b322f9-2e16-4395-bfd8-0bab3097ab46]. Total = 1."
    )
    rewritten = agent._finalize_derivation(derivation, evidence)

    assert "86b322f9" not in rewritten
    assert "icici-bank-ar-2025-boards-report.pdf p. 13" in rewritten


def test_an_absent_derivation_stays_absent():
    from packages.deep_research.agent import DeepResearchAgent
    from packages.generation.strategies.generation import StructuredGeneration

    agent = DeepResearchAgent.__new__(DeepResearchAgent)
    agent._fmt = StructuredGeneration(config={"model": "test"})
    assert agent._finalize_derivation(None, []) is None


# ---------------------------------------------------------------------------
# Structured derivations — the model states the plan, Python computes
# ---------------------------------------------------------------------------


def _synthesis_agent():
    from packages.deep_research.agent import DeepResearchAgent
    from packages.generation.strategies.generation import StructuredGeneration
    import structlog

    agent = DeepResearchAgent.__new__(DeepResearchAgent)
    agent._fmt = StructuredGeneration(config={"model": "test"})
    agent.logger = structlog.get_logger("test")
    return agent


def _computation(operation: str, *values, **kw):
    from packages.deep_research.schemas import Computation, Operand

    return Computation(
        operation=operation,
        explanation=kw.get("explanation", ""),
        operands=[
            Operand(value=v, unit=kw.get("unit"), currency=kw.get("currency"),
                    source_chunk_id=f"c-{i}")
            for i, v in enumerate(values, start=1)
        ],
    )


def test_the_total_is_computed_not_taken_from_the_model():
    """The reported failure: right figures extracted, wrong sum stated."""
    from packages.deep_research.schemas import DeepSynthesis

    agent = _synthesis_agent()
    synthesis = DeepSynthesis(
        answer="see working",
        computation=_computation("total", "₹1,50,000", "₹2,75,000", "₹98,500"),
    )
    text, report = agent._compute_derivation(synthesis)

    assert report["computed"] is True
    assert report["result"] == "₹5,23,500"
    # Every operand keeps its citation in the working shown to the user.
    assert "[c-1]" in text and "[c-2]" in text and "[c-3]" in text


def test_units_declared_on_operands_are_applied():
    from packages.deep_research.schemas import DeepSynthesis

    agent = _synthesis_agent()
    synthesis = DeepSynthesis(
        computation=_computation("total", "1,077.68", "423.72", unit="billion", currency="INR")
    )
    _text, report = agent._compute_derivation(synthesis)
    assert report["result"] == "₹1,501.4 billion"


def test_an_incompatible_combination_is_refused_not_computed():
    from packages.deep_research.schemas import DeepSynthesis

    agent = _synthesis_agent()
    synthesis = DeepSynthesis(computation=_computation("add", "₹5 crore", "12.5%"))
    _text, report = agent._compute_derivation(synthesis)
    assert report["computed"] is False
    assert "cannot combine" in report["error"]


def test_an_unreadable_operand_stops_the_computation():
    """A total missing one input is worse than admitting it could not be computed."""
    from packages.deep_research.schemas import DeepSynthesis

    agent = _synthesis_agent()
    synthesis = DeepSynthesis(
        derivation="the model's own prose",
        computation=_computation("total", "₹5 crore", "Rs 2/1000"),
    )
    text, report = agent._compute_derivation(synthesis)
    assert report["computed"] is False
    assert "could not read" in report["error"]
    # Falls back to the prose rather than losing the answer.
    assert text == "the model's own prose"


def test_an_answer_needing_no_computation_is_untouched():
    from packages.deep_research.schemas import DeepSynthesis

    agent = _synthesis_agent()
    text, report = agent._compute_derivation(DeepSynthesis(derivation="plain prose"))
    assert text == "plain prose"
    assert report["computed"] is False


def test_the_synthesis_prompt_still_forbids_outside_knowledge():
    """Prompt-integrity invariants must survive the rewrite."""
    from packages.deep_research import prompts

    lowered = prompts.DEEP_SYNTHESIS_PROMPT.lower()
    assert "derive" in lowered
    assert "do not use outside knowledge" in lowered
    # And it must now tell the model not to do the arithmetic itself.
    assert "do not do the arithmetic yourself" in lowered


# ---------------------------------------------------------------------------
# The computed figure must reach the answer sentence
# ---------------------------------------------------------------------------

_OK = {"computed": True, "result": "₹45,00,000"}


def test_the_placeholder_is_replaced_with_the_computed_figure():
    agent = _synthesis_agent()
    out = agent._apply_computed_result("Sandeep Batra earned <<RESULT>> in FY25.", _OK)
    assert out == "Sandeep Batra earned ₹45,00,000 in FY25."


def test_placeholder_matching_tolerates_spacing_and_case():
    agent = _synthesis_agent()
    assert "₹45,00,000" in agent._apply_computed_result("He earned << result >>.", _OK)


def test_the_field_name_written_as_a_placeholder_is_repaired():
    """The reported bug: "the total ... is computation", with the figure nowhere."""
    agent = _synthesis_agent()
    out = agent._apply_computed_result(
        "The total amount earned by Sandeep Batra in 2024-25 is computation.", _OK
    )
    assert out == "The total amount earned by Sandeep Batra in 2024-25 is ₹45,00,000."
    assert "computation" not in out


def test_ordinary_prose_containing_the_word_computation_is_not_mangled():
    agent = _synthesis_agent()
    out = agent._apply_computed_result(
        "The computation of interest follows the stated method.", _OK
    )
    assert "The computation of interest follows the stated method." in out


def test_a_missing_placeholder_still_surfaces_the_figure():
    """Arbitrary prose cannot be repaired, but the number must not be lost."""
    agent = _synthesis_agent()
    out = agent._apply_computed_result("His remuneration is summarised above.", _OK)
    assert "₹45,00,000" in out


def test_an_unsubstituted_placeholder_never_reaches_the_reader():
    agent = _synthesis_agent()
    out = agent._apply_computed_result(
        "He earned <<RESULT>> in FY25.", {"computed": False, "error": "unreadable"}
    )
    assert "<<RESULT>>" not in out
    assert "could not be computed" in out


def test_an_answer_with_no_computation_is_left_alone():
    agent = _synthesis_agent()
    text = "The report does not state a figure."
    assert agent._apply_computed_result(text, {"computed": False}) == text


def test_the_prompt_asks_for_the_token_the_code_substitutes():
    """Prompt and code must agree, or the placeholder silently survives to the user."""
    from packages.deep_research import agent as agent_module
    from packages.deep_research import prompts

    assert "<<RESULT>>" in prompts.DEEP_SYNTHESIS_PROMPT
    assert agent_module._RESULT_TOKEN_RE.search("<<RESULT>>")


def test_the_prompt_token_survives_format_rendering():
    """Brace placeholders would be mangled by .format(); this one must not be."""
    from packages.deep_research.prompts import DEEP_SYNTHESIS_PROMPT

    rendered = DEEP_SYNTHESIS_PROMPT.format(
        query="q", evidence="e", known_facts="f",
        style_instruction="s", symbol_instruction="y",
    )
    assert "<<RESULT>>" in rendered


# ---------------------------------------------------------------------------
# Seeded hops — executing a plan the grounded planner already made
# ---------------------------------------------------------------------------


def _seed_plan(approach, steps):
    from packages.retrieval.query_transform.schemas import RetrievalPlan

    return RetrievalPlan(approach=approach, steps=steps, max_hops=3)


def _plan_step(step_id, question, *, kind=None, table_id=None, depends_on=None):
    from packages.retrieval.query_transform.schemas import PlanStepKind, RetrievalPlanStep

    return RetrievalPlanStep(
        id=step_id,
        kind=kind or PlanStepKind.RETRIEVE,
        question=question,
        table_id=table_id,
        depends_on=depends_on or [],
    )


class _FakeTableQueryAgent:
    """Stands in for TableQueryAgent, returning a computed-result chunk."""

    def __init__(self, result_chunk: Chunk | None = None, fail: bool = False) -> None:
        self.result_chunk = result_chunk
        self.fail = fail
        self.questions: list[str] = []
        self.table_ids: list[str | None] = []

    async def execute(self, input_data: AgentInput, context: ExecutionContext) -> AgentResult:
        self.questions.append(input_data.data.get("query"))
        self.table_ids.append(input_data.data.get("table_id"))
        if self.fail:
            raise RuntimeError("duckdb exploded")
        chunks = list(input_data.data.get("context") or [])
        if self.result_chunk is not None:
            chunks = [self.result_chunk] + chunks
        return AgentResult(success=True, data=chunks)


@pytest.mark.asyncio
async def test_a_seeded_hop_skips_the_planning_call():
    """The grounded plan is better information than the loop's blind first guess."""
    from packages.retrieval.query_transform.schemas import PlanApproach

    llm = _StubLLMClient()
    retrieval = _FakeRetrievalAgent([[_chunk("c1")]])
    agent = _build_agent(llm, retrieval)

    await agent._execute_internal(
        AgentInput(
            data=_payload(
                seed_plan=_seed_plan(
                    PlanApproach.MULTI_STEP,
                    [_plan_step("s1", "FY25 revenue?"), _plan_step("s2", "FY24 revenue?")],
                )
            )
        ),
        ExecutionContext(),
        None,
    )

    assert llm.plan_calls == 0
    assert retrieval.queries == ["FY25 revenue?", "FY24 revenue?"]


@pytest.mark.asyncio
async def test_dependent_steps_run_in_separate_hops():
    from packages.retrieval.query_transform.schemas import PlanApproach

    llm = _StubLLMClient()
    retrieval = _FakeRetrievalAgent([[_chunk("c1")], [_chunk("c2")]], repeat_last=False)
    agent = _build_agent(llm, retrieval, DeepResearchRuntimeConfig(max_depth=3))

    result = await agent._execute_internal(
        AgentInput(
            data=_payload(
                seed_plan=_seed_plan(
                    PlanApproach.MULTI_STEP,
                    [
                        _plan_step("s1", "which branch charges most?"),
                        _plan_step("s2", "that branch in FY24?", depends_on=["s1"]),
                    ],
                )
            )
        ),
        ExecutionContext(),
        None,
    )

    assert retrieval.queries == ["which branch charges most?", "that branch in FY24?"]
    report = result.metadata["deep_research"]
    assert report["depth_reached"] == 2


@pytest.mark.asyncio
async def test_a_single_pass_plan_skips_reflection():
    """One hop has no second hop for a reflection to inform."""
    from packages.retrieval.query_transform.schemas import PlanApproach

    llm = _StubLLMClient()
    agent = _build_agent(llm, _FakeRetrievalAgent([[_chunk("c1")]]))

    await agent._execute_internal(
        AgentInput(
            data=_payload(
                seed_plan=_seed_plan(
                    PlanApproach.SINGLE_PASS, [_plan_step("s1", "what are the fees?")]
                )
            )
        ),
        ExecutionContext(),
        None,
    )

    assert llm.reflect_calls == 0
    assert llm.plan_calls == 0


@pytest.mark.asyncio
async def test_a_table_step_reaches_the_table_agent():
    """Retrieval finds text and cannot compute; this is the gap the step closes."""
    from packages.retrieval.query_transform.schemas import PlanApproach, PlanStepKind

    table_agent = _FakeTableQueryAgent(result_chunk=_chunk("computed", "SUM = 1,077.68"))
    agent = DeepResearchAgent(
        retrieval_agent=_FakeRetrievalAgent([[_chunk("c1")]]),
        reranking_agent=_FakeReRankingAgent(),
        llm_config=_LLM_CONFIG,
        config=DeepResearchRuntimeConfig(max_depth=2),
        llm_client=_StubLLMClient(),
        table_query_agent=table_agent,
    )

    result = await agent._execute_internal(
        AgentInput(
            data=_payload(
                seed_plan=_seed_plan(
                    PlanApproach.TABLE_FIRST,
                    [
                        _plan_step(
                            "s1",
                            "total fees?",
                            kind=PlanStepKind.TABLE_QUERY,
                            table_id="tbl-fees",
                        )
                    ],
                )
            )
        ),
        ExecutionContext(),
        None,
    )

    assert table_agent.questions == ["total fees?"]
    assert result.metadata["deep_research"]["evidence_chunks"] >= 1


@pytest.mark.asyncio
async def test_a_table_step_uses_the_intent_when_one_was_planned():
    from packages.retrieval.query_transform.schemas import PlanApproach, PlanStepKind

    table_agent = _FakeTableQueryAgent(result_chunk=_chunk("computed"))
    step = _plan_step("s1", "fees?", kind=PlanStepKind.TABLE_QUERY, table_id="tbl-1")
    step.table_intent = "sum of fee column for FY25"

    agent = DeepResearchAgent(
        retrieval_agent=_FakeRetrievalAgent([[]]),
        reranking_agent=_FakeReRankingAgent(),
        llm_config=_LLM_CONFIG,
        config=DeepResearchRuntimeConfig(max_depth=1),
        llm_client=_StubLLMClient(),
        table_query_agent=table_agent,
    )

    await agent._execute_internal(
        AgentInput(data=_payload(seed_plan=_seed_plan(PlanApproach.TABLE_FIRST, [step]))),
        ExecutionContext(),
        None,
    )

    assert table_agent.questions == ["sum of fee column for FY25"]


@pytest.mark.asyncio
async def test_a_failing_table_step_does_not_fail_the_query():
    """It degrades to the retrieved text, as the standalone table agent does."""
    from packages.retrieval.query_transform.schemas import PlanApproach, PlanStepKind

    agent = DeepResearchAgent(
        retrieval_agent=_FakeRetrievalAgent([[_chunk("c1")]]),
        reranking_agent=_FakeReRankingAgent(),
        llm_config=_LLM_CONFIG,
        config=DeepResearchRuntimeConfig(max_depth=1),
        llm_client=_StubLLMClient(),
        table_query_agent=_FakeTableQueryAgent(fail=True),
    )

    result = await agent._execute_internal(
        AgentInput(
            data=_payload(
                seed_plan=_seed_plan(
                    PlanApproach.TABLE_FIRST,
                    [
                        _plan_step("s1", "context?"),
                        _plan_step(
                            "s2", "total?", kind=PlanStepKind.TABLE_QUERY, table_id="t"
                        ),
                    ],
                )
            )
        ),
        ExecutionContext(),
        None,
    )

    assert result.success
    hops = result.metadata["deep_research"]["sub_questions"]
    assert any(hop["error"] for hop in hops)


@pytest.mark.asyncio
async def test_a_table_step_without_a_table_agent_is_skipped_not_fatal():
    from packages.retrieval.query_transform.schemas import PlanApproach, PlanStepKind

    agent = _build_agent(
        _StubLLMClient(),
        _FakeRetrievalAgent([[_chunk("c1")]]),
        DeepResearchRuntimeConfig(max_depth=1),
    )

    result = await agent._execute_internal(
        AgentInput(
            data=_payload(
                seed_plan=_seed_plan(
                    PlanApproach.TABLE_FIRST,
                    [_plan_step("s1", "t?", kind=PlanStepKind.TABLE_QUERY, table_id="t")],
                )
            )
        ),
        ExecutionContext(),
        None,
    )

    assert result.success


@pytest.mark.asyncio
async def test_hops_beyond_the_plan_fall_back_to_the_loops_own_planner():
    """The plan seeds the start; the loop still reasons for itself afterwards."""
    from packages.retrieval.query_transform.schemas import PlanApproach

    llm = _StubLLMClient(
        plan_responses=[
            {
                "sufficient": False,
                "reasoning": "need more",
                "sub_questions": [{"question": "follow-up?", "reason": "gap"}],
            }
        ]
    )
    retrieval = _FakeRetrievalAgent([[_chunk("c1")], [_chunk("c2")]], repeat_last=False)
    agent = _build_agent(llm, retrieval, DeepResearchRuntimeConfig(max_depth=3))

    await agent._execute_internal(
        AgentInput(
            data=_payload(
                seed_plan=_seed_plan(PlanApproach.DEEP, [_plan_step("s1", "seeded?")])
            )
        ),
        ExecutionContext(),
        None,
    )

    assert retrieval.queries == ["seeded?", "follow-up?"]
    assert llm.plan_calls >= 1


@pytest.mark.asyncio
async def test_no_seed_plan_leaves_the_loop_exactly_as_it_was():
    llm = _StubLLMClient(
        plan_responses=[
            {
                "sufficient": False,
                "reasoning": "r",
                "sub_questions": [{"question": "unplanned?", "reason": "x"}],
            }
        ]
    )
    retrieval = _FakeRetrievalAgent([[_chunk("c1")]])
    agent = _build_agent(llm, retrieval)

    await agent._execute_internal(AgentInput(data=_payload()), ExecutionContext(), None)

    assert llm.plan_calls >= 1
    assert retrieval.queries == ["unplanned?"]


@pytest.mark.asyncio
async def test_a_bounded_plan_stops_when_its_steps_are_done():
    """A planner that saw the corpus decided the scope; don't re-open it blindly."""
    from packages.retrieval.query_transform.schemas import PlanApproach

    llm = _StubLLMClient()
    retrieval = _FakeRetrievalAgent([[_chunk("c1")], [_chunk("c2")]], repeat_last=False)
    agent = _build_agent(llm, retrieval, DeepResearchRuntimeConfig(max_depth=3))

    result = await agent._execute_internal(
        AgentInput(
            data=_payload(
                seed_plan=_seed_plan(
                    PlanApproach.MULTI_STEP,
                    [
                        _plan_step("s1", "first?"),
                        _plan_step("s2", "second?", depends_on=["s1"]),
                    ],
                )
            )
        ),
        ExecutionContext(),
        None,
    )

    assert llm.plan_calls == 0
    assert result.metadata["deep_research"]["stopped_because"] in {
        "seed_plan_completed",
        "max_depth_reached",
    }


@pytest.mark.asyncio
async def test_the_planned_table_id_reaches_the_table_agent():
    """Without it the agent re-derives the top-ranked table and ignores the plan."""
    from packages.retrieval.query_transform.schemas import PlanApproach, PlanStepKind

    table_agent = _FakeTableQueryAgent(result_chunk=_chunk("computed"))
    agent = DeepResearchAgent(
        retrieval_agent=_FakeRetrievalAgent([[]]),
        reranking_agent=_FakeReRankingAgent(),
        llm_config=_LLM_CONFIG,
        config=DeepResearchRuntimeConfig(max_depth=1),
        llm_client=_StubLLMClient(),
        table_query_agent=table_agent,
    )

    await agent._execute_internal(
        AgentInput(
            data=_payload(
                seed_plan=_seed_plan(
                    PlanApproach.TABLE_FIRST,
                    [
                        _plan_step(
                            "s1",
                            "committee chairs?",
                            kind=PlanStepKind.TABLE_QUERY,
                            table_id="tbl-committees",
                        )
                    ],
                )
            )
        ),
        ExecutionContext(),
        None,
    )

    assert table_agent.table_ids == ["tbl-committees"]


@pytest.mark.asyncio
async def test_the_table_catalog_reaches_the_table_agent_but_not_the_evidence():
    """A planned table retrieval never ranked must still be reachable — without
    dumping thirty schema descriptions into the generation context."""
    from packages.retrieval.query_transform.schemas import PlanApproach, PlanStepKind

    catalog = [_chunk(f"cat-{i}", "Queryable table: something") for i in range(3)]
    computed = _chunk("computed", "SUM = 42")

    class _EchoTableAgent(_FakeTableQueryAgent):
        async def execute(self, input_data, context):
            self.questions.append(input_data.data.get("query"))
            self.table_ids.append(input_data.data.get("table_id"))
            # Behaves like the real agent: returns everything it was given, with
            # the computed result prepended.
            return AgentResult(
                success=True,
                data=[computed] + list(input_data.data.get("context") or []),
            )

    table_agent = _EchoTableAgent()
    agent = DeepResearchAgent(
        retrieval_agent=_FakeRetrievalAgent([[]]),
        reranking_agent=_FakeReRankingAgent(),
        llm_config=_LLM_CONFIG,
        config=DeepResearchRuntimeConfig(max_depth=1),
        llm_client=_StubLLMClient(),
        table_query_agent=table_agent,
    )

    result = await agent._execute_internal(
        AgentInput(
            data=_payload(
                table_catalog=catalog,
                seed_plan=_seed_plan(
                    PlanApproach.TABLE_FIRST,
                    [
                        _plan_step(
                            "s1", "total?", kind=PlanStepKind.TABLE_QUERY, table_id="t-1"
                        )
                    ],
                ),
            )
        ),
        ExecutionContext(),
        None,
    )

    # One computed chunk in evidence, not the three catalog entries.
    assert result.metadata["deep_research"]["evidence_chunks"] == 1


@pytest.mark.asyncio
async def test_catalogued_tables_are_not_query_candidates():
    """Every table in `context` gets queried, so folding ~30 catalogued schemas in
    there would fire ~30 SQL generations. The catalog resolves, it does not
    enumerate."""
    from packages.retrieval.query_transform.schemas import PlanApproach, PlanStepKind

    catalog = [_chunk(f"cat-{i}", "Queryable table: something") for i in range(3)]
    seen: dict[str, list] = {}

    class _RecordingTableAgent(_FakeTableQueryAgent):
        async def execute(self, input_data, context):
            seen["context"] = list(input_data.data.get("context") or [])
            seen["catalog"] = list(input_data.data.get("catalog") or [])
            return AgentResult(success=True, data=seen["context"])

    table_agent = _RecordingTableAgent()
    agent = DeepResearchAgent(
        retrieval_agent=_FakeRetrievalAgent([[_chunk("evidence-1")]]),
        reranking_agent=_FakeReRankingAgent(),
        llm_config=_LLM_CONFIG,
        config=DeepResearchRuntimeConfig(max_depth=1),
        llm_client=_StubLLMClient(),
        table_query_agent=table_agent,
    )

    await agent._execute_internal(
        AgentInput(
            data=_payload(
                table_catalog=catalog,
                seed_plan=_seed_plan(
                    PlanApproach.TABLE_FIRST,
                    [
                        _plan_step("s1", "context?"),
                        _plan_step(
                            "s2", "total?", kind=PlanStepKind.TABLE_QUERY, table_id="t-1"
                        ),
                    ],
                ),
            )
        ),
        ExecutionContext(),
        None,
    )

    assert [c.id for c in seen["catalog"]] == ["cat-0", "cat-1", "cat-2"]
    assert not any(c.id.startswith("cat-") for c in seen["context"])


# ---------------------------------------------------------------------------
# Execution Inspector detail for the escalation row
# ---------------------------------------------------------------------------


def _debug_context() -> ExecutionContext:
    context = ExecutionContext()
    context.metadata["capture_step_details"] = True
    return context


def _engaged_sections(context: ExecutionContext) -> dict[str, Any]:
    from packages.core.step_details import collected_step_details

    details = [
        entry
        for entry in collected_step_details(context)
        if entry["step_id"] == "deep-engaged"
    ]
    assert details, "the escalation row recorded no detail"
    return {section["title"]: section for section in details[0]["sections"]}


@pytest.mark.asyncio
async def test_the_escalation_row_records_the_plan_and_the_outcome():
    """Opening "Deep research engaged" used to show only its one-line summary,
    because nothing ever recorded detail against that row."""
    llm = _StubLLMClient(
        default_plan={
            "sufficient": False,
            "reasoning": "revenue needs both years",
            "sub_questions": [{"question": "revenue in 2024", "reason": "one side of the change"}],
        },
    )
    retrieval = _FakeRetrievalAgent([[_chunk("c-1")], [_chunk("c-2")]], repeat_last=False)
    agent = _build_agent(llm, retrieval, DeepResearchRuntimeConfig(max_depth=1))
    context = _debug_context()

    await agent.execute(AgentInput(data=_payload()), context)

    sections = _engaged_sections(context)
    run = {item["label"]: item["value"] for item in sections["Run"]["items"]}
    assert run["Question"] == "What is the change in revenue?"
    assert run["Engaged because"] == "missing information"

    # The planning decision itself — the thing that was missing.
    assert "revenue needs both years" in sections["Hop 1 — planned"]["content"]
    assert "revenue in 2024" in sections["Hop 1 — planned"]["content"]
    assert "Planning prompt (hop 1)" in sections

    outcome = {item["label"]: item["value"] for item in sections["Outcome"]["items"]}
    assert outcome["Hops used"] == "1"
    assert outcome["Stopped because"]
    researched = sections["Sub-questions researched"]
    assert researched["rows"][0][1].startswith("revenue in 2024")


@pytest.mark.asyncio
async def test_a_supplied_plan_is_shown_step_by_step():
    """When the query planner supplied a plan, that plan is what a reader wants —
    not a reconstruction from the hops that happened to run."""
    from packages.retrieval.query_transform.schemas import (
        PlanApproach,
        RetrievalPlan,
        RetrievalPlanStep,
    )

    seed_plan = RetrievalPlan(
        approach=PlanApproach.DEEP,
        max_hops=2,
        reasoning="needs both years before comparing",
        answer_contract="State both figures and the change.",
        steps=[
            RetrievalPlanStep(id="s1", question="revenue in 2023", reason="baseline"),
            RetrievalPlanStep(
                id="s2", question="revenue in 2024", reason="comparison", depends_on=["s1"]
            ),
        ],
    )
    llm = _StubLLMClient(default_plan={"sufficient": True, "sub_questions": []})
    retrieval = _FakeRetrievalAgent([[_chunk("c-1")], [_chunk("c-2")]], repeat_last=True)
    agent = _build_agent(llm, retrieval, DeepResearchRuntimeConfig(max_depth=2))
    context = _debug_context()

    await agent.execute(AgentInput(data=_payload(seed_plan=seed_plan)), context)

    sections = _engaged_sections(context)
    plan = sections["Plan"]
    assert plan["kind"] == "table"
    questions = [row[3] for row in plan["rows"]]
    assert questions == ["revenue in 2023", "revenue in 2024"]
    # Dependencies are how multi-degree querying is expressed, so they are shown.
    assert plan["rows"][1][5] == "s1"
    assert "needs both years" in sections["Planner reasoning"]["content"]
    assert "State both figures" in sections["Answer contract"]["content"]


@pytest.mark.asyncio
async def test_no_step_detail_is_recorded_without_the_capture_flag():
    from packages.core.step_details import collected_step_details

    llm = _StubLLMClient(default_plan={"sufficient": True, "sub_questions": []})
    agent = _build_agent(llm, _FakeRetrievalAgent([[_chunk("c-1")]]))
    context = ExecutionContext()

    await agent.execute(AgentInput(data=_payload()), context)

    assert collected_step_details(context) == []
