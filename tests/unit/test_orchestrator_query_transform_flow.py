from __future__ import annotations

from dataclasses import dataclass
from unittest.mock import MagicMock
from uuid import uuid4

import pytest

from packages.core.context import ExecutionContext
from packages.core.registry import ToolRegistry
from packages.orchestration.execution_plan import ExecutionPlan, ExecutionStep
from packages.orchestration.orchestrator import GlobalOrchestrator
from packages.orchestration.planner import PlannerAgent
from packages.orchestration.workflow_context import WorkflowContext
from packages.retrieval.query_transform.schemas import (
    QueryTransformOutput,
    RetrievalIntent,
    RetrievalStrategy,
    RetrieverHints,
)
from packages.shared.types import AgentResult, Chunk, GenerationResult, Query, RetrievalResult


def _make_orchestrator() -> GlobalOrchestrator:
    planner = MagicMock(spec=PlannerAgent)
    return GlobalOrchestrator(
        planner=planner,
        decision_engine=MagicMock(),
        state_store=MagicMock(),
    )


def test_build_step_input_uses_query_transform_output_for_retrieval() -> None:
    orchestrator = _make_orchestrator()
    workflow_query = Query(
        id="q1",
        text="raw user query",
        parameters={"existing": "value"},
        metadata={"query_type": "conceptual"},
    )
    workflow_context = WorkflowContext(query=workflow_query)

    transform_step_id = uuid4()
    retrieval_step = ExecutionStep(
        agent_name="RetrievalAgent",
        input_data={"query": workflow_query.text},
        dependencies=[transform_step_id],
    )
    transform_output = QueryTransformOutput(
        normalized_query="normalized user query",
        rewritten_queries=["rewrite one", "rewrite two"],
        keyword_queries=["keyword query"],
        semantic_queries=["semantic query"],
        metadata_filters={"language": "en"},
        retrieval_intent=RetrievalIntent.CONCEPTUAL,
        retrieval_strategy=RetrievalStrategy.SEMANTIC,
        retriever_hints=RetrieverHints(
            top_k=12,
            use_mmr=True,
            preferred_document_types=["faq"],
        ),
        hypothetical_document="synthetic passage",
        inferred_document_types=["guide"],
        ambiguity_score=0.2,
        confidence_score=0.9,
    )
    results = {
        transform_step_id: AgentResult(success=True, data=transform_output),
    }

    built_query = orchestrator._build_step_input(retrieval_step, results, workflow_context)

    assert isinstance(built_query, Query)
    assert built_query.text == "normalized user query"
    assert built_query.parameters["existing"] == "value"
    assert built_query.parameters["top_k"] == 12
    assert built_query.metadata["original_query_text"] == "raw user query"
    assert built_query.metadata["normalized_query"] == "normalized user query"
    assert built_query.metadata["rewritten_queries"] == ["rewrite one", "rewrite two"]
    assert built_query.metadata["keyword_queries"] == ["keyword query"]
    assert built_query.metadata["semantic_queries"] == ["semantic query"]
    assert built_query.metadata["metadata_filters"] == {"language": "en"}
    assert built_query.metadata["retrieval_strategy"] == "RetrievalStrategy.SEMANTIC"
    assert built_query.metadata["retrieval_intent"] == "RetrievalIntent.CONCEPTUAL"
    assert built_query.metadata["document_type"] == "faq"
    assert built_query.metadata["need_diversity"] is True
    assert built_query.metadata["hypothetical_document"] == "synthetic passage"


def _probe_result(chunks: list[Chunk]) -> AgentResult:
    return AgentResult(
        success=True,
        data=RetrievalResult(chunks=chunks, scores=[1.0] * len(chunks), metadata={}),
    )


def test_probe_chunks_reach_the_transform_agent_as_retrieval_context(tmp_path) -> None:
    """The corpus digest is what makes the transform stage data-aware at all."""
    import pandas as pd

    artifact = tmp_path / "fees.parquet"
    pd.DataFrame({"branch": ["BR1"], "fee": [250.0]}).to_parquet(artifact)

    orchestrator = _make_orchestrator()
    workflow_context = WorkflowContext(query=Query(id="q1", text="what does BR1 charge?"))

    probe_step_id = uuid4()
    transform_step = ExecutionStep(
        agent_name="QueryTransformAgent",
        input_data={"query": "what does BR1 charge?"},
        dependencies=[probe_step_id],
    )
    chunks = [
        Chunk(
            id="schema-1",
            content="Table: branch fees\n- branch (str)\n- fee (decimal)",
            document_id="doc-1",
            chunk_index=0,
            metadata={
                "content_type": "table_schema",
                "table_artifact_path": str(artifact),
                "table_id": "tbl-1",
                "table_columns": ["branch", "fee"],
            },
        ),
        Chunk(
            id="c1",
            content="Branch fees were revised in FY25.",
            document_id="doc-1",
            chunk_index=1,
            metadata={"filename": "policy.pdf", "document_type": "policy"},
        ),
    ]

    built = orchestrator._build_step_input(
        transform_step, {probe_step_id: _probe_result(chunks)}, workflow_context
    )

    digest = built["retrieval_context"]
    assert digest["probe_chunk_count"] == 2
    assert [table["table_id"] for table in digest["tables"]] == ["tbl-1"]
    assert digest["document_types"] == ["policy"]
    # Kept on the workflow so later stages can validate a plan against it.
    assert workflow_context.get_metadata("evidence_digest") is not None


def test_transform_input_is_unchanged_when_no_probe_ran() -> None:
    """Without the probe the transform stage must behave exactly as it did before."""
    orchestrator = _make_orchestrator()
    workflow_context = WorkflowContext(query=Query(id="q1", text="hello"))

    transform_step = ExecutionStep(
        agent_name="QueryTransformAgent",
        input_data={"query": "hello"},
        dependencies=[],
    )

    built = orchestrator._build_step_input(transform_step, {}, workflow_context)

    assert built == {"query": "hello"}
    assert "retrieval_context" not in built


def test_an_empty_probe_adds_no_retrieval_context() -> None:
    """A digest with nothing in it is worse than none — it reads as 'corpus is empty'."""
    orchestrator = _make_orchestrator()
    workflow_context = WorkflowContext(query=Query(id="q1", text="hello"))

    probe_step_id = uuid4()
    transform_step = ExecutionStep(
        agent_name="QueryTransformAgent",
        input_data={"query": "hello"},
        dependencies=[probe_step_id],
    )

    built = orchestrator._build_step_input(
        transform_step, {probe_step_id: _probe_result([])}, workflow_context
    )

    assert "retrieval_context" not in built


def _generation_step(dependency_id):
    return ExecutionStep(
        agent_name="GenerationAgent",
        input_data={"query": "compare FY24 and FY25"},
        dependencies=[dependency_id],
        parameters={"strategy": "standard"},
    )


def _eligible_plan():
    from packages.retrieval.query_transform.schemas import (
        PresentationIntent,
        PresentationLayout,
        RetrievalPlan,
    )

    return RetrievalPlan(
        presentation=PresentationIntent(
            eligible=True, layout=PresentationLayout.COMPARISON
        )
    )


def _generation_input(orchestrator, workflow_context, monkeypatch, *, enabled: bool):
    from packages.shared.config import Settings

    settings = Settings()
    settings.planning.presentation_enabled = enabled
    monkeypatch.setattr(
        "packages.orchestration.orchestrator.get_settings", lambda: settings
    )

    rerank_id = uuid4()
    step = _generation_step(rerank_id)
    results = {
        rerank_id: AgentResult(
            success=True, data=RetrievalResult(chunks=[], scores=[], metadata={})
        )
    }
    built = orchestrator._build_step_input(step, results, workflow_context)
    return step, built


def test_an_eligible_plan_switches_generation_to_presentation(monkeypatch) -> None:
    """The plan is built before the transform runs, so this can only be decided now."""
    orchestrator = _make_orchestrator()
    workflow_context = WorkflowContext(query=Query(id="q1", text="compare"))
    workflow_context.set_metadata("retrieval_plan", _eligible_plan())

    step, built = _generation_input(
        orchestrator, workflow_context, monkeypatch, enabled=True
    )

    assert step.parameters["strategy"] == "presentation"
    assert step.parameters["layout"] == "comparison"
    assert built["presentation_layout"] == "comparison"


def test_the_strategy_is_untouched_when_presentation_is_disabled(monkeypatch) -> None:
    orchestrator = _make_orchestrator()
    workflow_context = WorkflowContext(query=Query(id="q1", text="compare"))
    workflow_context.set_metadata("retrieval_plan", _eligible_plan())

    step, built = _generation_input(
        orchestrator, workflow_context, monkeypatch, enabled=False
    )

    assert step.parameters["strategy"] == "standard"
    assert "presentation_layout" not in built


def test_an_ineligible_plan_leaves_the_policy_choice_alone(monkeypatch) -> None:
    from packages.retrieval.query_transform.schemas import RetrievalPlan

    orchestrator = _make_orchestrator()
    workflow_context = WorkflowContext(query=Query(id="q1", text="what is X?"))
    workflow_context.set_metadata("retrieval_plan", RetrievalPlan())

    step, _ = _generation_input(
        orchestrator, workflow_context, monkeypatch, enabled=True
    )

    assert step.parameters["strategy"] == "standard"


def test_no_plan_leaves_the_policy_choice_alone(monkeypatch) -> None:
    orchestrator = _make_orchestrator()
    workflow_context = WorkflowContext(query=Query(id="q1", text="what is X?"))

    step, _ = _generation_input(
        orchestrator, workflow_context, monkeypatch, enabled=True
    )

    assert step.parameters["strategy"] == "standard"


def test_a_multi_step_plan_asks_for_the_evidence_loop() -> None:
    """Escalating only on a bad-looking answer would ignore the planner's judgement."""
    from packages.retrieval.query_transform.schemas import PlanApproach, RetrievalPlan

    workflow_context = WorkflowContext(query=Query(id="q1", text="compare"))
    workflow_context.set_metadata(
        "retrieval_plan", RetrievalPlan(approach=PlanApproach.MULTI_STEP)
    )

    assert GlobalOrchestrator._plan_wants_the_loop(workflow_context) is True


def test_a_single_pass_plan_does_not_ask_for_the_loop() -> None:
    from packages.retrieval.query_transform.schemas import RetrievalPlan

    workflow_context = WorkflowContext(query=Query(id="q1", text="what is X?"))
    workflow_context.set_metadata("retrieval_plan", RetrievalPlan())

    assert GlobalOrchestrator._plan_wants_the_loop(workflow_context) is False
    assert GlobalOrchestrator._plan_wants_the_loop(WorkflowContext()) is False


def test_capture_evaluation_payload_records_transformed_query() -> None:
    orchestrator = _make_orchestrator()
    evaluation_payload: dict = {}

    orchestrator._capture_evaluation_payload(
        evaluation_payload=evaluation_payload,
        agent_name="QueryTransformAgent",
        step_input_data=None,
        result=AgentResult(
            success=True,
            data=QueryTransformOutput(normalized_query="normalized user query"),
        ),
    )

    assert evaluation_payload["transformed_query"] == "normalized user query"


@dataclass
class _RecordingAgent:
    result: AgentResult

    def __post_init__(self) -> None:
        self.calls = []

    async def execute(self, agent_input, context):
        self.calls.append((agent_input, context))
        return self.result


@pytest.mark.asyncio
async def test_execute_plan_stops_on_failed_result_and_does_not_run_downstream_step() -> None:
    orchestrator = _make_orchestrator()
    failing_agent = _RecordingAgent(
        AgentResult(success=False, data=None, error="upstream failed")
    )
    downstream_agent = _RecordingAgent(
        AgentResult(success=True, data={"unexpected": True})
    )

    orchestrator.register_agent("QueryTransformAgent", failing_agent)
    orchestrator.register_agent("RetrievalAgent", downstream_agent)

    plan = ExecutionPlan()
    first_step = plan.add_step(
        agent_name="QueryTransformAgent",
        input_data={"query": "raw user query"},
    )
    second_step = plan.add_step(
        agent_name="RetrievalAgent",
        input_data={"query": "raw user query"},
        dependencies=[first_step.step_id],
    )

    result = await orchestrator._execute_plan(
        plan=plan,
        workflow_context=WorkflowContext(query=Query(id="q1", text="raw user query")),
        context=ExecutionContext(),
    )

    assert result.success is False
    assert result.error == "upstream failed"
    assert first_step.status.name == "FAILED"
    assert second_step.status.name == "PENDING"
    assert len(failing_agent.calls) == 1
    assert downstream_agent.calls == []


@pytest.mark.asyncio
async def test_execute_plan_attaches_async_evaluation_payload_to_final_result() -> None:
    orchestrator = _make_orchestrator()

    retrieval_result = RetrievalResult(
        chunks=[
            Chunk(
                id="chunk-1",
                content="RAG combines retrieval with generation.",
                document_id="doc-1",
                chunk_index=0,
                metadata={"source": "doc-1.pdf", "corpus_id": "corpus-1"},
            )
        ],
        scores=[0.92],
        metadata={"corpus_id": "corpus-1", "document_ids": ["doc-1"]},
    )
    reranked_result = RetrievalResult(
        chunks=retrieval_result.chunks,
        scores=[0.97],
        metadata={"document_ids": ["doc-1"]},
    )
    generation_result = GenerationResult(
        text="RAG is retrieval-augmented generation.",
        citations=["chunk-1"],
        metadata={"source_chunk_ids": ["chunk-1"]},
    )

    retrieval_agent = _RecordingAgent(AgentResult(success=True, data=retrieval_result))
    reranking_agent = _RecordingAgent(AgentResult(success=True, data=reranked_result))
    generation_agent = _RecordingAgent(AgentResult(success=True, data=generation_result))

    orchestrator.register_agent("RetrievalAgent", retrieval_agent)
    orchestrator.register_agent("ReRankingAgent", reranking_agent)
    orchestrator.register_agent("GenerationAgent", generation_agent)

    plan = ExecutionPlan()
    retrieval_step = plan.add_step(
        agent_name="RetrievalAgent",
        input_data={"query": "What is RAG?"},
    )
    rerank_step = plan.add_step(
        agent_name="ReRankingAgent",
        input_data={},
        dependencies=[retrieval_step.step_id],
    )
    plan.add_step(
        agent_name="GenerationAgent",
        input_data={"query": "What is RAG?"},
        dependencies=[rerank_step.step_id],
    )

    result = await orchestrator._execute_plan(
        plan=plan,
        workflow_context=WorkflowContext(query=Query(id="q1", text="What is RAG?")),
        context=ExecutionContext(),
    )

    payload = result.metadata["evaluation_payload"]
    assert payload["query"] == "What is RAG?"
    assert payload["response"] == "RAG is retrieval-augmented generation."
    assert payload["retrieved_chunks"][0]["id"] == "chunk-1"
    assert payload["reranked_chunks"][0]["id"] == "chunk-1"
    assert payload["citations"] == ["chunk-1"]
    assert "RAG combines retrieval with generation." in payload["context_used"]

# ---------------------------------------------------------------------------
# Execution Inspector detail
# ---------------------------------------------------------------------------


def _inspector_plan() -> tuple[ExecutionPlan, GlobalOrchestrator]:
    orchestrator = _make_orchestrator()

    retrieval_result = RetrievalResult(
        chunks=[
            Chunk(
                id="chunk-1",
                content="RAG combines retrieval with generation.",
                document_id="doc-1",
                chunk_index=0,
                metadata={"source": "doc-1.pdf", "page_start": 4},
            )
        ],
        scores=[0.92],
        metadata={"corpus_id": "corpus-1"},
    )
    orchestrator.register_agent(
        "RetrievalAgent", _RecordingAgent(AgentResult(success=True, data=retrieval_result))
    )
    orchestrator.register_agent(
        "TableQueryAgent",
        _RecordingAgent(
            AgentResult(
                success=True,
                data=retrieval_result.chunks,
                metadata={
                    "table_query": {
                        "ran": True,
                        "table_id": "t1",
                        "sql": "SELECT AVG(fee) FROM tbl",
                        "row_count": 1,
                        "truncated": False,
                    }
                },
            )
        ),
    )
    orchestrator.register_agent(
        "GenerationAgent",
        _RecordingAgent(
            AgentResult(
                success=True,
                data=GenerationResult(text="RAG is retrieval-augmented generation.", citations=["chunk-1"]),
            )
        ),
    )

    plan = ExecutionPlan()
    retrieval_step = plan.add_step(agent_name="RetrievalAgent", input_data={"query": "What is RAG?"})
    table_step = plan.add_step(
        agent_name="TableQueryAgent",
        input_data={},
        dependencies=[retrieval_step.step_id],
    )
    plan.add_step(
        agent_name="GenerationAgent",
        input_data={"query": "What is RAG?"},
        dependencies=[table_step.step_id],
    )
    return plan, orchestrator


@pytest.mark.asyncio
async def test_execute_plan_publishes_step_details_keyed_by_step_id() -> None:
    """The inspector matches a detail to a timeline row by step_id, and the
    timeline ids come from these same plan steps."""
    plan, orchestrator = _inspector_plan()
    context = ExecutionContext()
    context.metadata["capture_step_details"] = True

    result = await orchestrator._execute_plan(
        plan=plan,
        workflow_context=WorkflowContext(query=Query(id="q1", text="What is RAG?")),
        context=context,
    )

    debug = result.metadata["execution_debug"]
    details = {entry["step_id"]: entry for entry in debug["step_details"]}
    assert set(details) == {str(step.step_id) for step in plan.steps}
    # The same keys the timeline builds its rows from.
    assert set(details) == {entry["step_id"] for entry in debug["execution_history"]}

    retrieval = {s["title"]: s for s in details[str(plan.steps[0].step_id)]["sections"]}
    assert retrieval["Retrieved chunks"]["chunks"][0]["score"] == 0.92
    assert "RAG combines retrieval" in retrieval["Retrieved chunks"]["chunks"][0]["content"]

    table = {s["title"]: s for s in details[str(plan.steps[1].step_id)]["sections"]}
    assert table["SQL"]["content"] == "SELECT AVG(fee) FROM tbl"


@pytest.mark.asyncio
async def test_execute_plan_records_no_step_details_without_the_capture_flag() -> None:
    plan, orchestrator = _inspector_plan()

    result = await orchestrator._execute_plan(
        plan=plan,
        workflow_context=WorkflowContext(query=Query(id="q1", text="What is RAG?")),
        context=ExecutionContext(),
    )

    assert result.metadata["execution_debug"]["step_details"] == []


@pytest.mark.asyncio
async def test_a_failed_step_still_gets_a_detail_entry() -> None:
    """A step that failed is the one a reader most wants to open."""
    orchestrator = _make_orchestrator()
    orchestrator.register_agent(
        "RetrievalAgent", _RecordingAgent(AgentResult(success=False, data=None, error="store offline"))
    )
    plan = ExecutionPlan()
    step = plan.add_step(agent_name="RetrievalAgent", input_data={"query": "q"})

    context = ExecutionContext()
    context.metadata["capture_step_details"] = True
    await orchestrator._execute_plan(
        plan=plan,
        workflow_context=WorkflowContext(query=Query(id="q1", text="q")),
        context=context,
    )

    from packages.core.step_details import collected_step_details

    details = collected_step_details(context)
    assert [entry["step_id"] for entry in details] == [str(step.step_id)]
    assert details[0]["sections"][0]["content"] == "store offline"
