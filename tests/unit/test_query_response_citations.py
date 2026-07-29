"""Unit tests for query response citation mapping."""

from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
from fastapi import HTTPException

import apps.api.routes.query as query_route
from packages.shared.types import GenerationResult
from packages.shared.types import AgentResult

from apps.api.routes.query import (
    _build_empty_retrieval_response,
    _build_query_response,
    execute_query,
    ConversationMessage,
    QueryRequest,
)


def test_build_query_response_maps_structured_citations():
    generation_result = GenerationResult(
        text="The refund policy allows returns within 30 days.",
        citations=["chunk-1"],
        metadata={
            "confidence": "high",
            "missing_information": False,
            "source_chunk_ids": ["chunk-1"],
            "citations": [
                {
                    "chunk_id": "chunk-1",
                    "document_id": "doc-1",
                    "filename": "policy.pdf",
                    "page_start": 4,
                    "page_end": 4,
                    "line_start": 12,
                    "line_end": 18,
                    "char_start": 8421,
                    "char_end": 8933,
                    "excerpt": "Returns are accepted within 30 days.",
                }
            ],
        },
    )

    response = _build_query_response(
        query_id="query-1",
        request_id="req-1",
        response_id="resp-1",
        generation_result=generation_result,
    )

    assert response.response == "The refund policy allows returns within 30 days."
    assert response.source_chunk_ids == ["chunk-1"]
    assert len(response.citations) == 1
    citation = response.citations[0]
    assert citation.chunk_id == "chunk-1"
    assert citation.document_id == "doc-1"
    assert citation.filename == "policy.pdf"
    assert citation.page_start == 4
    assert citation.line_start == 12
    assert citation.excerpt == "Returns are accepted within 30 days."


def test_build_query_response_returns_empty_citations_when_missing():
    generation_result = GenerationResult(
        text="answer",
        citations=[],
        metadata={"source_chunk_ids": []},
    )

    response = _build_query_response(
        query_id="query-2",
        request_id="req-2",
        response_id="resp-2",
        generation_result=generation_result,
    )

    assert response.citations == []


def test_build_empty_retrieval_response_marks_missing_information():
    response = _build_empty_retrieval_response(
        query_id="query-3",
        request_id="req-3",
        response_id="resp-3",
    )

    assert response.confidence == "low"
    assert response.missing_information is True
    assert response.source_chunk_ids == []
    assert response.citations == []
    assert "Re-ingest the document" in response.response


@pytest.mark.asyncio
async def test_execute_query_returns_graceful_response_when_elasticsearch_index_is_empty():
    class _Pipeline:
        async def run(self, query, context):
            return AgentResult(
                success=False,
                data=None,
                error="Elasticsearch index is empty; index chunks before retrieval.",
            )

    request = QueryRequest(query="Who is the director?")
    http_request = SimpleNamespace(state=SimpleNamespace(request_id="req-4", response_id="resp-4"))

    response = await execute_query(request, http_request, query_pipeline=_Pipeline())

    assert response.request_id == "req-4"
    assert response.response_id == "resp-4"
    assert response.confidence == "low"
    assert response.missing_information is True
    assert response.source_chunk_ids == []
    assert response.citations == []


@pytest.mark.asyncio
async def test_execute_query_preserves_http_exception_details():
    class _Pipeline:
        async def run(self, query, context):
            return AgentResult(success=False, data=None, error="boom")

    request = QueryRequest(query="Who is the director?")
    http_request = SimpleNamespace(state=SimpleNamespace(request_id="req-5", response_id="resp-5"))

    with pytest.raises(HTTPException) as exc_info:
        await execute_query(request, http_request, query_pipeline=_Pipeline())

    assert exc_info.value.status_code == 500
    assert exc_info.value.detail == "boom"


@pytest.mark.asyncio
async def test_execute_query_schedules_async_evaluation_without_changing_response(monkeypatch):
    scheduled = []

    class _Evaluator:
        def schedule(self, **kwargs):
            scheduled.append(kwargs)
            return True

    monkeypatch.setattr(query_route, "get_async_query_evaluator", lambda request: _Evaluator())

    class _Pipeline:
        async def run(self, query, context):
            return AgentResult(
                success=True,
                data=GenerationResult(
                    text="RAG is retrieval-augmented generation.",
                    citations=["chunk-1"],
                    metadata={"source_chunk_ids": ["chunk-1"]},
                ),
                metadata={
                    "evaluation_payload": {
                        "query": "What is RAG?",
                        "response": "RAG is retrieval-augmented generation.",
                        "retrieved_chunks": [
                            {
                                "id": "chunk-1",
                                "content": "RAG combines retrieval and generation.",
                            }
                        ],
                        "context_used": "[chunk-1] RAG combines retrieval and generation.",
                        "citations": ["chunk-1"],
                    }
                },
            )

    request = QueryRequest(query="What is RAG?")
    http_request = SimpleNamespace(
        state=SimpleNamespace(request_id="req-6", response_id="resp-6"),
        app=SimpleNamespace(state=SimpleNamespace(injector=MagicMock())),
    )

    response = await execute_query(request, http_request, query_pipeline=_Pipeline())

    assert response.response == "RAG is retrieval-augmented generation."
    assert len(scheduled) == 1
    assert scheduled[0]["query_id"]
    assert scheduled[0]["request_id"] == "req-6"
    assert scheduled[0]["payload"]["query"] == "What is RAG?"


@pytest.mark.asyncio
async def test_execute_query_passes_conversation_history_into_query_metadata():
    captured = {}

    class _Pipeline:
        async def run(self, query, context):
            captured["metadata"] = dict(query.metadata)
            captured["session_id"] = context.session_id
            return AgentResult(
                success=True,
                data=GenerationResult(
                    text="The answer uses the prior turn.",
                    citations=[],
                    metadata={"source_chunk_ids": []},
                ),
            )

    request = QueryRequest(
        query="Is this value in rupees or dollars?",
        session_id="doc-42",
        response_style="comprehensive",
        conversation_history=[
            ConversationMessage(
                role="user",
                content="What was ICICI's profit after tax in fiscal year 2024-25?",
            ),
            ConversationMessage(
                role="assistant",
                content="ICICI Bank's profit after tax for fiscal 2025 was 472.27 billion.",
            ),
        ],
    )
    http_request = SimpleNamespace(state=SimpleNamespace(request_id="req-7", response_id="resp-7"))

    response = await execute_query(request, http_request, query_pipeline=_Pipeline())

    assert response.response == "The answer uses the prior turn."
    assert captured["session_id"] == "doc-42"
    assert captured["metadata"]["response_style"] == "comprehensive"
    assert captured["metadata"]["conversation_history"] == [
        {
            "role": "user",
            "content": "What was ICICI's profit after tax in fiscal year 2024-25?",
        },
        {
            "role": "assistant",
            "content": "ICICI Bank's profit after tax for fiscal 2025 was 472.27 billion.",
        },
    ]
