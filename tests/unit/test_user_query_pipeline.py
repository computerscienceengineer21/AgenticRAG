"""Unit tests for the user query facade."""

from __future__ import annotations

from dataclasses import dataclass

import pytest

from agentic_rag.query.pipelines.user_query import UserQueryPipeline
from packages.core.context import ExecutionContext
from packages.shared.types import AgentResult, Query


@dataclass
class _FakeOrchestrator:
    result: AgentResult

    def __post_init__(self) -> None:
        self.calls = []

    async def execute_query(self, query, context):
        self.calls.append((query, context))
        return self.result


@pytest.mark.asyncio
async def test_run_delegates_query_to_orchestrator():
    orchestrator = _FakeOrchestrator(AgentResult(success=True, data={"answer": "ok"}))
    pipeline = UserQueryPipeline(orchestrator=orchestrator)

    query = Query(id="q1", text="What is RAG?")
    context = ExecutionContext()
    result = await pipeline.run(query, context)

    assert result.data == {"answer": "ok"}
    assert orchestrator.calls[0][0] is query
    assert orchestrator.calls[0][1] is context
