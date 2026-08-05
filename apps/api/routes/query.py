"""Query endpoints."""

import asyncio
import json
import re
import structlog
from typing import Any, Dict, List, Optional, Tuple, Literal
from uuid import uuid4

from fastapi import APIRouter, Depends, HTTPException, Request
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field, ValidationError

from agentic_rag.query import UserQueryPipeline
from packages.core.context import ExecutionContext
from packages.ingestion.utils.locators import is_word_document
from packages.ingestion.vector_store_agent import QdrantVectorStore
from packages.observability.evaluation.async_query_evaluator import AsyncQueryEvaluator
from packages.orchestration.orchestrator import GlobalOrchestrator
from packages.retrieval.sparse_store.elasticsearch_store import ElasticsearchSparseStore
from packages.shared.config import get_settings
from packages.shared.types import GenerationResult, Query

logger = structlog.get_logger(__name__)

router = APIRouter()

_EMPTY_RETRIEVAL_ERROR_MARKERS = (
    "elasticsearch index is empty",
    "qdrant collection is empty",
    "index chunks before retrieval",
    "run sparseindexagent or index_chunks() first",
)


class ConversationMessage(BaseModel):
    """Relevant prior chat message used for follow-up disambiguation."""

    role: Literal["user", "assistant"] = Field(..., description="Message role")
    content: str = Field(..., min_length=1, description="Message text")


class QueryRequest(BaseModel):
    """Query request model."""

    model_config = {
        "json_schema_extra": {
            "example": {
                "query": "string",
                "parameters": {},
                "corpus_id": None,
                "document_id": None,
                "user_id": "string",
                "session_id": "string",
            }
        }
    }

    query: str = Field(..., description="User query")
    parameters: Dict[str, Any] = Field(default_factory=dict, description="Query parameters")
    response_style: Literal["concise", "comprehensive", "genz"] = Field(
        "concise",
        description=(
            "Desired answer style: 'concise' and 'comprehensive' set detail level; "
            "'genz' keeps the same grounded facts in a casual Gen Z voice"
        ),
    )
    corpus_id: Optional[str] = Field(
        None,
        description="Corpus identifier to scope retrieval",
        json_schema_extra={"example": None},
    )
    document_id: Optional[str] = Field(
        None,
        description="Document identifier to scope retrieval",
        json_schema_extra={"example": None},
    )
    document_ids: Optional[List[str]] = Field(
        None,
        description="Multiple document identifiers to scope retrieval across",
        json_schema_extra={"example": None},
    )
    user_id: Optional[str] = Field(None, description="User identifier")
    session_id: Optional[str] = Field(None, description="Session identifier")
    conversation_history: List[ConversationMessage] = Field(
        default_factory=list,
        description="Relevant prior conversation turns for context-aware follow-up queries",
    )


class CitationLink(BaseModel):
    """Clickable link extracted from an HTML source chunk."""

    text: str
    href: str


class Citation(BaseModel):
    """Structured source citation with document locators."""

    chunk_id: str
    document_id: str
    filename: Optional[str] = None
    page_start: Optional[int] = None
    page_end: Optional[int] = None
    line_start: Optional[int] = None
    line_end: Optional[int] = None
    char_start: Optional[int] = None
    char_end: Optional[int] = None
    excerpt: Optional[str] = None
    source_url: Optional[str] = Field(
        None,
        description="Primary page URL for this citation (e.g. canonical or detail page)",
    )
    links: List[CitationLink] = Field(
        default_factory=list,
        description="Clickable links found in the cited chunk",
    )


class ExecutionDebugChunk(BaseModel):
    """Compact chunk payload for playground execution inspection."""

    id: str
    content: Optional[str] = None
    document_id: Optional[str] = None
    chunk_index: Optional[int] = None
    source: Optional[str] = None
    filename: Optional[str] = None
    page_start: Optional[int] = None
    page_end: Optional[int] = None
    source_url: Optional[str] = None
    links: List[CitationLink] = Field(default_factory=list)


class ExecutionDebugStepChunk(BaseModel):
    """One evidence passage attached to a step detail, with its score."""

    id: str = ""
    content: str = ""
    truncated: bool = False
    score: Optional[float] = None
    document_id: Optional[str] = None
    filename: Optional[str] = None
    page_start: Optional[int] = None


class ExecutionDebugStepKeyValue(BaseModel):
    """One scalar fact about a step."""

    label: str = ""
    value: str = ""


class ExecutionDebugStepSection(BaseModel):
    """One renderable block inside a step's detail view.

    ``kind`` discriminates how the playground renders it, so a new agent can
    publish detail without any frontend change. Only the fields relevant to the
    kind are populated.
    """

    kind: str = "text"
    title: str = ""
    truncated: bool = False
    # kind == "text" | "code"
    content: Optional[str] = None
    language: Optional[str] = None
    # kind == "kv"
    items: List[ExecutionDebugStepKeyValue] = Field(default_factory=list)
    # kind == "table"
    columns: List[str] = Field(default_factory=list)
    rows: List[List[str]] = Field(default_factory=list)
    row_count: Optional[int] = None
    empty_note: Optional[str] = Field(
        None, description="Shown instead of the table when it has no rows"
    )
    # kind == "chunks"
    chunks: List[ExecutionDebugStepChunk] = Field(default_factory=list)
    total: Optional[int] = None


class ExecutionDebugStepDetail(BaseModel):
    """What one pipeline step actually did, keyed to its timeline row."""

    step_id: str
    agent_name: Optional[str] = None
    label: Optional[str] = None
    sections: List[ExecutionDebugStepSection] = Field(default_factory=list)


class ExecutionDebugHistoryEntry(BaseModel):
    """Single orchestration step recorded during query execution."""

    step_id: Optional[str] = None
    agent_name: Optional[str] = None
    success: Optional[bool] = None
    timestamp: Optional[str] = None
    duration_ms: Optional[int] = None


class ExecutionDebugTransformationEntry(BaseModel):
    """Compact transform tool audit entry."""

    tool: str = ""
    description: str = ""


class DeepResearchHop(BaseModel):
    """One retrieval sub-question issued by the deep research agent."""

    question: str = ""
    reason: str = ""
    depth: Optional[int] = None
    chunks_found: Optional[int] = None
    new_chunks: Optional[int] = None
    duration_ms: Optional[int] = None
    error: Optional[str] = None


class DeepResearchDebug(BaseModel):
    """Summary of a deep research escalation, when one ran."""

    engaged: bool = False
    trigger_reason: Optional[str] = Field(
        None, description="Why normal RAG was judged insufficient"
    )
    depth_reached: Optional[int] = None
    hops_used: Optional[int] = None
    stopped_because: Optional[str] = None
    derivation: Optional[str] = Field(
        None, description="Working shown when the answer is a computed value"
    )
    evidence_chunks: Optional[int] = None
    duration_ms: Optional[int] = None
    sub_questions: List[DeepResearchHop] = Field(default_factory=list)
    known_facts: List[str] = Field(default_factory=list)
    remaining_gaps: List[str] = Field(default_factory=list)


class ExecutionDebug(BaseModel):
    """Optional debug payload for the query playground."""

    original_query: Optional[str] = None
    transformed_query: Optional[str] = None
    query_transform_skipped: Optional[bool] = None
    query_transform_skip_reason: Optional[str] = None
    retrieval_intent: Optional[str] = None
    retrieval_strategy: Optional[str] = None
    query_type: Optional[str] = None
    rewritten_queries: List[str] = Field(default_factory=list)
    applied_tools: List[str] = Field(default_factory=list)
    transformation_trace: List[ExecutionDebugTransformationEntry] = Field(default_factory=list)
    keyword_queries: List[str] = Field(default_factory=list)
    semantic_queries: List[str] = Field(default_factory=list)
    retrieved_chunks: List[ExecutionDebugChunk] = Field(default_factory=list)
    reranked_chunks: List[ExecutionDebugChunk] = Field(default_factory=list)
    step_details: List[ExecutionDebugStepDetail] = Field(
        default_factory=list,
        description="Per-step inputs, prompts and outputs for the Execution Inspector",
    )
    retrieval_backend: Optional[str] = None
    generation_model: Optional[str] = None
    generation_strategy: Optional[str] = None
    generation_provider: Optional[str] = None
    execution_history: List[ExecutionDebugHistoryEntry] = Field(default_factory=list)
    deep_research: Optional[DeepResearchDebug] = None


class PresentationPoint(BaseModel):
    """One plotted value. ``x`` is a category or period label, ``y`` the measure."""

    x: str = ""
    y: float


class PresentationSeries(BaseModel):
    """A named line or bar series."""

    name: str = ""
    points: List[PresentationPoint] = Field(default_factory=list)


class PresentationEvent(BaseModel):
    """One dated entry on a timeline."""

    date: str = ""
    label: str = ""


class PresentationItem(BaseModel):
    """One named thing in a comparison, with its attributes."""

    label: str = ""
    attributes: Dict[str, str] = Field(default_factory=dict)


class PresentationBlock(BaseModel):
    """One renderable piece of an answer.

    ``kind`` discriminates how the playground renders it, exactly as
    ``ExecutionDebugStepSection`` does, so a new block kind needs no frontend
    change beyond one case. Fields not relevant to a kind are simply absent.

    Every figure in a block has been checked against the retrieved evidence — see
    ``packages.generation.presentation.verify_blocks`` — so a block that reaches
    here is one whose numbers appear in a source or came out of the query engine.
    """

    kind: Literal["kpi", "bar", "line", "table", "comparison", "timeline", "callout"]
    title: str = ""
    # kpi
    label: Optional[str] = None
    value: Optional[str] = None
    delta: Optional[str] = None
    # bar / line
    x_label: Optional[str] = None
    y_label: Optional[str] = None
    series: List[PresentationSeries] = Field(default_factory=list)
    # table / comparison
    columns: List[str] = Field(default_factory=list)
    rows: List[List[str]] = Field(default_factory=list)
    items: List[PresentationItem] = Field(default_factory=list)
    # timeline
    events: List[PresentationEvent] = Field(default_factory=list)
    # callout
    text: Optional[str] = None
    tone: Optional[str] = None

    source_chunk_ids: List[str] = Field(default_factory=list)


class Presentation(BaseModel):
    """The visual form of an answer, when the planner judged one warranted."""

    layout: str = "prose"
    blocks: List[PresentationBlock] = Field(default_factory=list)


class QueryResponse(BaseModel):
    """Query response model — answer text plus a small set of quality metadata."""

    query_id: str
    request_id: str
    response_id: str
    response: str = Field(..., description="Generated answer text")
    confidence: Optional[str] = Field(
        None, description="Answer confidence: low, medium, or high"
    )
    missing_information: Optional[bool] = Field(
        None, description="Whether retrieved context was insufficient"
    )
    source_chunk_ids: List[str] = Field(
        default_factory=list,
        description="Chunk IDs used as evidence (UUIDs from retrieval)",
    )
    citations: List[Citation] = Field(
        default_factory=list,
        description="Structured citations with extension-specific locators (page or char offsets), line numbers, and excerpts",
    )
    presentation: Optional[Presentation] = Field(
        None,
        description=(
            "Renderable blocks when the query planner judged the answer worth "
            "showing visually and every figure in them was verified against the "
            "retrieved evidence. Absent for ordinary prose answers."
        ),
    )
    execution_debug: Optional[ExecutionDebug] = Field(
        None,
        description="Pipeline debug metadata when include_debug is enabled",
    )


def _extract_structured_payload(text: str) -> Optional[Dict[str, Any]]:
    """Backward-compatible parse when generation still returns JSON in text."""
    cleaned = text.strip()
    if not cleaned:
        return None
    try:
        parsed = json.loads(cleaned)
        if isinstance(parsed, dict):
            return parsed
    except json.JSONDecodeError:
        pass

    match = re.search(r"```json\s*(.*?)\s*```", cleaned, re.DOTALL)
    if not match:
        match = re.search(r"```\s*(.*?)\s*```", cleaned, re.DOTALL)
    if match:
        cleaned = match.group(1).strip()

    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start == -1 or end == -1 or end <= start:
        return None

    try:
        parsed = json.loads(cleaned[start : end + 1])
    except json.JSONDecodeError:
        return None
    return parsed if isinstance(parsed, dict) else None


def _optional_int(value: Any) -> Optional[int]:
    if value is None:
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _parse_citation_links(raw_links: Any) -> List[CitationLink]:
    if not isinstance(raw_links, list):
        return []
    links: List[CitationLink] = []
    for item in raw_links:
        if not isinstance(item, dict):
            continue
        text = str(item.get("text") or "").strip()
        href = str(item.get("href") or "").strip()
        if text and href:
            links.append(CitationLink(text=text, href=href))
    return links


def _parse_citations(raw_citations: Any) -> List[Citation]:
    if not isinstance(raw_citations, list):
        return []

    citations: List[Citation] = []
    for item in raw_citations:
        if not isinstance(item, dict):
            continue
        chunk_id = item.get("chunk_id")
        document_id = item.get("document_id")
        if not chunk_id or not document_id:
            continue
        filename = str(item["filename"]) if item.get("filename") else None
        locator_fields: Dict[str, Optional[int]] = {}
        if is_word_document(filename):
            locator_fields["char_start"] = _optional_int(item.get("char_start"))
            locator_fields["char_end"] = _optional_int(item.get("char_end"))
        else:
            locator_fields["page_start"] = _optional_int(item.get("page_start"))
            locator_fields["page_end"] = _optional_int(item.get("page_end"))

        citations.append(
            Citation(
                chunk_id=str(chunk_id),
                document_id=str(document_id),
                filename=filename,
                line_start=_optional_int(item.get("line_start")),
                line_end=_optional_int(item.get("line_end")),
                excerpt=str(item["excerpt"]) if item.get("excerpt") else None,
                source_url=str(item["source_url"]) if item.get("source_url") else None,
                links=_parse_citation_links(item.get("links")),
                **locator_fields,
            )
        )
    return citations


def _parse_execution_debug(raw_debug: Any) -> Optional[ExecutionDebug]:
    if not isinstance(raw_debug, dict):
        return None

    def _parse_chunks(raw_chunks: Any) -> List[ExecutionDebugChunk]:
        if not isinstance(raw_chunks, list):
            return []
        chunks: List[ExecutionDebugChunk] = []
        for item in raw_chunks[:10]:
            if not isinstance(item, dict):
                continue
            chunk_id = str(item.get("id") or "")
            if not chunk_id:
                continue
            chunks.append(
                ExecutionDebugChunk(
                    id=chunk_id,
                    content=str(item["content"]) if item.get("content") else None,
                    document_id=str(item["document_id"]) if item.get("document_id") else None,
                    chunk_index=_optional_int(item.get("chunk_index")),
                    source=str(item["source"]) if item.get("source") else None,
                    filename=str(item["filename"]) if item.get("filename") else None,
                    page_start=_optional_int(item.get("page_start")),
                    page_end=_optional_int(item.get("page_end")),
                    source_url=str(item["source_url"]) if item.get("source_url") else None,
                    links=_parse_citation_links(item.get("links")),
                )
            )
        return chunks

    def _parse_history(raw_history: Any) -> List[ExecutionDebugHistoryEntry]:
        if not isinstance(raw_history, list):
            return []
        history: List[ExecutionDebugHistoryEntry] = []
        for item in raw_history:
            if not isinstance(item, dict):
                continue
            timestamp = item.get("timestamp")
            history.append(
                ExecutionDebugHistoryEntry(
                    step_id=str(item["step_id"]) if item.get("step_id") else None,
                    agent_name=str(item["agent_name"]) if item.get("agent_name") else None,
                    success=bool(item["success"]) if item.get("success") is not None else None,
                    timestamp=str(timestamp) if timestamp is not None else None,
                    duration_ms=_optional_int(item.get("duration_ms")),
                )
            )
        return history

    def _parse_step_details(raw_details: Any) -> List[ExecutionDebugStepDetail]:
        if not isinstance(raw_details, list):
            return []
        details: List[ExecutionDebugStepDetail] = []
        for item in raw_details:
            if not isinstance(item, dict) or not item.get("step_id"):
                continue
            sections: List[ExecutionDebugStepSection] = []
            for raw_section in item.get("sections") or []:
                if not isinstance(raw_section, dict):
                    continue
                sections.append(
                    ExecutionDebugStepSection(
                        kind=str(raw_section.get("kind") or "text"),
                        title=str(raw_section.get("title") or ""),
                        truncated=bool(raw_section.get("truncated")),
                        content=str(raw_section["content"])
                        if raw_section.get("content") is not None
                        else None,
                        language=str(raw_section["language"])
                        if raw_section.get("language")
                        else None,
                        items=[
                            ExecutionDebugStepKeyValue(
                                label=str(entry.get("label") or ""),
                                value=str(entry.get("value") or ""),
                            )
                            for entry in (raw_section.get("items") or [])
                            if isinstance(entry, dict)
                        ],
                        columns=[str(column) for column in (raw_section.get("columns") or [])],
                        rows=[
                            [str(cell) for cell in row]
                            for row in (raw_section.get("rows") or [])
                            if isinstance(row, (list, tuple))
                        ],
                        row_count=_optional_int(raw_section.get("row_count")),
                        empty_note=str(raw_section["empty_note"])
                        if raw_section.get("empty_note")
                        else None,
                        chunks=[
                            ExecutionDebugStepChunk(
                                id=str(chunk.get("id") or ""),
                                content=str(chunk.get("content") or ""),
                                truncated=bool(chunk.get("truncated")),
                                score=float(chunk["score"])
                                if chunk.get("score") is not None
                                else None,
                                document_id=str(chunk["document_id"])
                                if chunk.get("document_id")
                                else None,
                                filename=str(chunk["filename"]) if chunk.get("filename") else None,
                                page_start=_optional_int(chunk.get("page_start")),
                            )
                            for chunk in (raw_section.get("chunks") or [])
                            if isinstance(chunk, dict)
                        ],
                        total=_optional_int(raw_section.get("total")),
                    )
                )
            details.append(
                ExecutionDebugStepDetail(
                    step_id=str(item["step_id"]),
                    agent_name=str(item["agent_name"]) if item.get("agent_name") else None,
                    label=str(item["label"]) if item.get("label") else None,
                    sections=sections,
                )
            )
        return details

    def _parse_string_list(raw_values: Any) -> List[str]:
        if not isinstance(raw_values, list):
            return []
        return [str(item) for item in raw_values if item is not None]

    def _parse_transformation_trace(raw_trace: Any) -> List[ExecutionDebugTransformationEntry]:
        if not isinstance(raw_trace, list):
            return []
        trace: List[ExecutionDebugTransformationEntry] = []
        for item in raw_trace[:10]:
            if not isinstance(item, dict):
                continue
            trace.append(
                ExecutionDebugTransformationEntry(
                    tool=str(item.get("tool") or item.get("tool_name") or ""),
                    description=str(item.get("description") or ""),
                )
            )
        return trace

    def _parse_deep_research(raw_deep: Any) -> Optional[DeepResearchDebug]:
        if not isinstance(raw_deep, dict) or not raw_deep.get("engaged"):
            return None
        hops: List[DeepResearchHop] = []
        for item in raw_deep.get("sub_questions") or []:
            if not isinstance(item, dict):
                continue
            hops.append(
                DeepResearchHop(
                    question=str(item.get("question") or ""),
                    reason=str(item.get("reason") or ""),
                    depth=_optional_int(item.get("depth")),
                    chunks_found=_optional_int(item.get("chunks_found")),
                    new_chunks=_optional_int(item.get("new_chunks")),
                    duration_ms=_optional_int(item.get("duration_ms")),
                    error=str(item["error"]) if item.get("error") else None,
                )
            )
        return DeepResearchDebug(
            engaged=True,
            trigger_reason=str(raw_deep["trigger_reason"])
            if raw_deep.get("trigger_reason")
            else None,
            depth_reached=_optional_int(raw_deep.get("depth_reached")),
            hops_used=_optional_int(raw_deep.get("hops_used")),
            stopped_because=str(raw_deep["stopped_because"])
            if raw_deep.get("stopped_because")
            else None,
            derivation=str(raw_deep["derivation"]) if raw_deep.get("derivation") else None,
            evidence_chunks=_optional_int(raw_deep.get("evidence_chunks")),
            duration_ms=_optional_int(raw_deep.get("duration_ms")),
            sub_questions=hops,
            known_facts=_parse_string_list(raw_deep.get("known_facts")),
            remaining_gaps=_parse_string_list(raw_deep.get("remaining_gaps")),
        )

    return ExecutionDebug(
        original_query=str(raw_debug["original_query"])
        if raw_debug.get("original_query")
        else None,
        transformed_query=str(raw_debug["transformed_query"])
        if raw_debug.get("transformed_query")
        else None,
        query_transform_skipped=bool(raw_debug["query_transform_skipped"])
        if raw_debug.get("query_transform_skipped") is not None
        else None,
        query_transform_skip_reason=str(raw_debug["query_transform_skip_reason"])
        if raw_debug.get("query_transform_skip_reason")
        else None,
        retrieval_intent=str(raw_debug["retrieval_intent"])
        if raw_debug.get("retrieval_intent")
        else None,
        retrieval_strategy=str(raw_debug["retrieval_strategy"])
        if raw_debug.get("retrieval_strategy")
        else None,
        query_type=str(raw_debug["query_type"]) if raw_debug.get("query_type") else None,
        rewritten_queries=_parse_string_list(raw_debug.get("rewritten_queries")),
        applied_tools=_parse_string_list(raw_debug.get("applied_tools")),
        transformation_trace=_parse_transformation_trace(raw_debug.get("transformation_trace")),
        keyword_queries=_parse_string_list(raw_debug.get("keyword_queries")),
        semantic_queries=_parse_string_list(raw_debug.get("semantic_queries")),
        retrieved_chunks=_parse_chunks(raw_debug.get("retrieved_chunks")),
        reranked_chunks=_parse_chunks(raw_debug.get("reranked_chunks")),
        step_details=_parse_step_details(raw_debug.get("step_details")),
        retrieval_backend=str(raw_debug["retrieval_backend"])
        if raw_debug.get("retrieval_backend")
        else None,
        generation_model=str(raw_debug["generation_model"])
        if raw_debug.get("generation_model")
        else None,
        generation_strategy=str(raw_debug["generation_strategy"])
        if raw_debug.get("generation_strategy")
        else None,
        generation_provider=str(raw_debug["generation_provider"])
        if raw_debug.get("generation_provider")
        else None,
        execution_history=_parse_history(raw_debug.get("execution_history")),
        deep_research=_parse_deep_research(raw_debug.get("deep_research")),
    )


def _build_query_response(
    *,
    query_id: str,
    request_id: str,
    response_id: str,
    generation_result: Any,
    include_debug: bool = False,
    result_metadata: Optional[Dict[str, Any]] = None,
) -> QueryResponse:
    """Map pipeline output: plain answer in response, quality fields alongside."""
    if not isinstance(generation_result, GenerationResult):
        return QueryResponse(
            query_id=query_id,
            request_id=request_id,
            response_id=response_id,
            response=str(generation_result) if generation_result is not None else "",
        )

    meta = generation_result.metadata or {}
    response_text = generation_result.text or ""
    confidence = meta.get("confidence")
    missing_information = meta.get("missing_information")
    source_chunk_ids = list(meta.get("source_chunk_ids") or generation_result.citations or [])
    citations = _parse_citations(meta.get("citations"))

    # Fallback for older runs that still embed JSON in text.
    if confidence is None and missing_information is None and not source_chunk_ids:
        structured = _extract_structured_payload(response_text)
        if structured and structured.get("answer") is not None:
            response_text = str(structured.get("answer", ""))
            if structured.get("confidence") is not None:
                confidence = str(structured["confidence"])
            if structured.get("missing_information") is not None:
                missing_information = bool(structured["missing_information"])
            raw_sources = structured.get("source_chunks") or []
            if isinstance(raw_sources, list):
                source_chunk_ids = [str(item) for item in raw_sources]

    if missing_information is not None:
        missing_information = bool(missing_information)
    if confidence is not None:
        confidence = str(confidence)

    execution_debug = None
    if include_debug:
        execution_debug = _parse_execution_debug(
            dict(result_metadata or {}).get("execution_debug")
        )

    return QueryResponse(
        query_id=query_id,
        request_id=request_id,
        response_id=response_id,
        response=response_text,
        confidence=confidence,
        missing_information=missing_information,
        source_chunk_ids=source_chunk_ids,
        citations=citations,
        presentation=_parse_presentation(meta.get("presentation")),
        execution_debug=execution_debug,
    )


def _parse_presentation(raw: Any) -> Optional[Presentation]:
    """Convert the generation strategy's verified blocks into the wire model.

    A malformed block costs only itself: the answer text is already complete without
    any of this, so a validation error here must never turn a good answer into a 500.
    """
    if not isinstance(raw, dict):
        return None

    blocks: List[PresentationBlock] = []
    for entry in raw.get("blocks") or []:
        if not isinstance(entry, dict):
            continue
        try:
            blocks.append(PresentationBlock(**entry))
        except ValidationError:
            logger.warning("presentation_block_dropped", kind=entry.get("kind"))

    if not blocks:
        return None
    return Presentation(layout=str(raw.get("layout") or "prose"), blocks=blocks)


def _is_empty_retrieval_error(error: Any) -> bool:
    message = str(error or "").lower()
    return any(marker in message for marker in _EMPTY_RETRIEVAL_ERROR_MARKERS)


def _build_empty_retrieval_response(
    *,
    query_id: str,
    request_id: str,
    response_id: str,
) -> QueryResponse:
    return _build_query_response(
        query_id=query_id,
        request_id=request_id,
        response_id=response_id,
        generation_result=GenerationResult(
            text=(
                "No indexed documents are available yet for retrieval. "
                "Re-ingest the document and try the query again."
            ),
            citations=[],
            metadata={
                "confidence": "low",
                "missing_information": True,
                "source_chunk_ids": [],
                "citations": [],
                "reason": "empty_retrieval_store",
            },
        ),
    )


def get_orchestrator(request: Request) -> GlobalOrchestrator:
    """
    Get orchestrator from DI container.
    
    Args:
        request: FastAPI request
        
    Returns:
        GlobalOrchestrator instance
    """
    injector = request.app.state.injector
    return injector.get(GlobalOrchestrator)


def get_async_query_evaluator(request: Request) -> Optional[AsyncQueryEvaluator]:
    """Get the async query evaluator when the app injector is available."""
    app = getattr(request, "app", None)
    state = getattr(app, "state", None)
    injector = getattr(state, "injector", None)
    if injector is None:
        return None
    try:
        return injector.get(AsyncQueryEvaluator)
    except Exception as exc:
        logger.warning("async_query_evaluator_unavailable", error=str(exc))
        return None


def get_query_pipeline(
    orchestrator: GlobalOrchestrator = Depends(get_orchestrator),
) -> UserQueryPipeline:
    """Get modular query pipeline facade."""
    return UserQueryPipeline(orchestrator=orchestrator)


def _sanitize_query_parameters(parameters: Dict[str, Any]) -> Dict[str, Any]:
    """Drop null-valued request parameters so downstream defaults can apply."""
    return {
        key: value
        for key, value in parameters.items()
        if value is not None
    }


def _build_query_metadata(request: QueryRequest) -> Dict[str, Any]:
    query_metadata: Dict[str, Any] = {"response_style": request.response_style}
    metadata_filters = dict(request.parameters.get("metadata_filters") or {})

    document_ids = [str(doc_id) for doc_id in (request.document_ids or []) if doc_id]

    if document_ids:
        # Multi-document scope: filter by document ids only. Selected documents
        # may span corpora (each upload batch has its own corpus), so a single
        # corpus filter is intentionally omitted here.
        query_metadata["document_ids"] = document_ids
        metadata_filters["document_id"] = document_ids
    else:
        if request.corpus_id:
            query_metadata["corpus_id"] = str(request.corpus_id)
            metadata_filters["corpus_id"] = str(request.corpus_id)
        if request.document_id:
            query_metadata["document_id"] = str(request.document_id)
            metadata_filters["document_id"] = str(request.document_id)

    if metadata_filters:
        query_metadata["metadata_filters"] = metadata_filters
    if request.conversation_history:
        query_metadata["conversation_history"] = [
            message.model_dump() for message in request.conversation_history
        ]
    return query_metadata


def _build_query_and_context(
    request: QueryRequest,
    http_request: Request,
) -> Tuple[Query, ExecutionContext]:
    """Build the query object and execution context (with retrieval stores)."""
    query = Query(
        id=str(uuid4()),
        text=request.query,
        parameters=_sanitize_query_parameters(request.parameters),
        metadata=_build_query_metadata(request),
    )

    context = ExecutionContext(
        user_id=request.user_id,
        session_id=request.session_id,
    )
    context.add_metadata("request_id", getattr(http_request.state, "request_id", ""))
    context.add_metadata("response_id", getattr(http_request.state, "response_id", ""))
    context.add_metadata("corpus_source_kind", "durable_store_only")
    # Prompts and result sets are only collected when the caller asked for debug
    # output — they are large and have no place in a production response.
    context.add_metadata(
        "capture_step_details", bool(request.parameters.get("include_debug"))
    )
    if request.corpus_id:
        context.add_metadata("corpus_id", str(request.corpus_id))
    if request.document_id:
        context.add_metadata("document_id", str(request.document_id))

    settings = get_settings()

    # BM25 sparse retrieval against ingested uploads (Elasticsearch)
    try:
        sparse_store = ElasticsearchSparseStore.from_settings()
        context.metadata["sparse_store"] = sparse_store
        context.add_metadata("sparse_store_backend", "elasticsearch")
    except Exception as exc:
        logger.warning("elasticsearch_sparse_store_unavailable", error=str(exc))

    # Dense retrieval against ingested uploads (Qdrant)
    try:
        vector_store = QdrantVectorStore(
            url=settings.vector_store.qdrant_url,
            collection_name="documents",
        )
        context.metadata["vector_store"] = vector_store
        context.add_metadata("vector_store_backend", "qdrant")
        context.add_metadata("vector_store_url", settings.vector_store.qdrant_url)
        context.add_metadata("corpus_source", settings.vector_store.qdrant_url)
    except Exception as exc:
        logger.warning("qdrant_vector_store_unavailable", error=str(exc))

    return query, context


@router.post("/query", response_model=QueryResponse)
async def execute_query(
    request: QueryRequest,
    http_request: Request,
    query_pipeline: UserQueryPipeline = Depends(get_query_pipeline),
) -> QueryResponse:
    """
    Execute a query through the RAG pipeline.
    
    Args:
        request: Query request
        orchestrator: Global orchestrator
        
    Returns:
        Query response
    """
    logger.info("query_request_received", query=request.query)
    request_id = getattr(http_request.state, "request_id", "")
    response_id = getattr(http_request.state, "response_id", "")
    
    try:
        query, context = _build_query_and_context(request, http_request)
        
        # Execute query
        result = await query_pipeline.run(query, context)
        
        if not result.success:
            if _is_empty_retrieval_error(result.error):
                logger.warning("query_empty_retrieval_store", error=result.error, query_id=query.id)
                return _build_empty_retrieval_response(
                    query_id=query.id,
                    request_id=request_id,
                    response_id=response_id,
                )
            raise HTTPException(status_code=500, detail=result.error)
        
        evaluator = get_async_query_evaluator(http_request)
        evaluation_payload = dict(result.metadata or {}).get("evaluation_payload")
        if evaluator is not None and evaluation_payload:
            evaluator.schedule(
                query_id=query.id,
                request_id=request_id,
                response_id=response_id,
                payload=evaluation_payload,
            )

        include_debug = bool(request.parameters.get("include_debug"))
        return _build_query_response(
            query_id=query.id,
            request_id=request_id,
            response_id=response_id,
            generation_result=result.data,
            include_debug=include_debug,
            result_metadata=dict(result.metadata or {}),
        )
        
    except HTTPException:
        raise
    except Exception as e:
        if _is_empty_retrieval_error(e):
            logger.warning("query_empty_retrieval_store", error=str(e), query_id=query.id)
            return _build_empty_retrieval_response(
                query_id=query.id,
                request_id=request_id,
                response_id=response_id,
            )
        logger.error("query_execution_failed", error=str(e), exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))


def _sse_frame(payload: Dict[str, Any]) -> str:
    """Serialize a dict as a Server-Sent Events data frame."""
    return f"data: {json.dumps(payload, default=str)}\n\n"


@router.post("/query/stream")
async def execute_query_stream(
    request: QueryRequest,
    http_request: Request,
    query_pipeline: UserQueryPipeline = Depends(get_query_pipeline),
) -> StreamingResponse:
    """
    Execute a query and stream real-time pipeline step events over SSE.

    Emits ``step_start`` / ``step_complete`` events as each agent runs, then a
    final ``done`` event carrying the full :class:`QueryResponse`, or an
    ``error`` event on failure.
    """
    logger.info("query_stream_request_received", query=request.query)

    query, context = _build_query_and_context(request, http_request)
    request_id = getattr(http_request.state, "request_id", "")
    response_id = getattr(http_request.state, "response_id", "")
    include_debug = bool(request.parameters.get("include_debug"))

    queue: "asyncio.Queue[Dict[str, Any]]" = asyncio.Queue()

    async def listener(event: Dict[str, Any]) -> None:
        await queue.put(event)

    context.metadata["step_listener"] = listener

    async def run_pipeline() -> Dict[str, Any]:
        """Run the pipeline and return the terminal SSE event payload."""
        try:
            result = await query_pipeline.run(query, context)

            if not result.success:
                if _is_empty_retrieval_error(result.error):
                    logger.warning(
                        "query_empty_retrieval_store", error=result.error, query_id=query.id
                    )
                    response = _build_empty_retrieval_response(
                        query_id=query.id,
                        request_id=request_id,
                        response_id=response_id,
                    )
                    return {"type": "done", "response": response.model_dump()}
                return {"type": "error", "detail": str(result.error)}

            evaluator = get_async_query_evaluator(http_request)
            evaluation_payload = dict(result.metadata or {}).get("evaluation_payload")
            if evaluator is not None and evaluation_payload:
                evaluator.schedule(
                    query_id=query.id,
                    request_id=request_id,
                    response_id=response_id,
                    payload=evaluation_payload,
                )

            response = _build_query_response(
                query_id=query.id,
                request_id=request_id,
                response_id=response_id,
                generation_result=result.data,
                include_debug=include_debug,
                result_metadata=dict(result.metadata or {}),
            )
            return {"type": "done", "response": response.model_dump()}
        except Exception as exc:
            if _is_empty_retrieval_error(exc):
                logger.warning(
                    "query_empty_retrieval_store", error=str(exc), query_id=query.id
                )
                response = _build_empty_retrieval_response(
                    query_id=query.id,
                    request_id=request_id,
                    response_id=response_id,
                )
                return {"type": "done", "response": response.model_dump()}
            logger.error("query_stream_execution_failed", error=str(exc), exc_info=True)
            return {"type": "error", "detail": str(exc)}

    async def event_generator():
        task = asyncio.create_task(run_pipeline())
        try:
            while True:
                queue_get = asyncio.create_task(queue.get())
                done, _ = await asyncio.wait(
                    {queue_get, task}, return_when=asyncio.FIRST_COMPLETED
                )

                # Drain any step events that arrived before the task finished.
                if queue_get in done:
                    yield _sse_frame(queue_get.result())
                else:
                    queue_get.cancel()

                if task in done:
                    # Flush any remaining buffered step events.
                    while not queue.empty():
                        yield _sse_frame(queue.get_nowait())
                    break

            yield _sse_frame(task.result())
        finally:
            if not task.done():
                task.cancel()

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


@router.get("/query/{query_id}")
async def get_query_status(query_id: str) -> Dict[str, Any]:
    """
    Get query execution status.
    
    Args:
        query_id: Query identifier
        
    Returns:
        Query status
    """
    # TODO: Implement query status tracking
    return {
        "query_id": query_id,
        "status": "completed",
    }
