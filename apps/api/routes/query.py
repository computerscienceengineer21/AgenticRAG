"""Query endpoints."""

import os
from pathlib import Path
import structlog
from typing import Any, Dict, List, Optional
from uuid import uuid4

from fastapi import APIRouter, Depends, HTTPException, Request
from pydantic import BaseModel, Field

from agentic_rag.query import UserQueryPipeline
from packages.core.context import ExecutionContext
from packages.orchestration.orchestrator import GlobalOrchestrator
from packages.retrieval.corpus_store import InMemoryCorpusStore
from packages.retrieval.sparse_store.elasticsearch_store import ElasticsearchSparseStore
from packages.shared.config import get_settings
from packages.shared.types import GenerationResult, Query

logger = structlog.get_logger(__name__)

router = APIRouter()

DEFAULT_CORPUS_PATH = (
    Path(__file__).resolve().parents[3] / "packages" / "retrieval" / "sample_data" / "corpus.json"
)


class QueryRequest(BaseModel):
    """Query request model."""

    query: str = Field(..., description="User query")
    parameters: Dict[str, Any] = Field(default_factory=dict, description="Query parameters")
    user_id: Optional[str] = Field(None, description="User identifier")
    session_id: Optional[str] = Field(None, description="Session identifier")


class QueryResponse(BaseModel):
    """Query response model."""

    query_id: str
    request_id: str
    response_id: str
    response: str
    citations: List[str] = Field(default_factory=list)
    metadata: Dict[str, Any] = Field(default_factory=dict)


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


def get_query_pipeline(
    orchestrator: GlobalOrchestrator = Depends(get_orchestrator),
) -> UserQueryPipeline:
    """Get modular query pipeline facade."""
    return UserQueryPipeline(orchestrator=orchestrator)


def _resolve_corpus_path(request: QueryRequest) -> Optional[Path]:
    candidate = (
        request.parameters.get("corpus_path")
        or request.parameters.get("corpus")
        or os.getenv("RAG_CORPUS_PATH")
        or os.getenv("CORPUS_PATH")
    )

    if candidate:
        return Path(str(candidate)).expanduser()

    if DEFAULT_CORPUS_PATH.exists():
        return DEFAULT_CORPUS_PATH

    return None


def _inject_corpus_if_available(
    request: QueryRequest,
    context: ExecutionContext,
    http_request: Request,
) -> None:
    if context.get_metadata("corpus") is not None:
        return

    latest_ingested_corpus = getattr(http_request.app.state, "latest_ingested_corpus", None)
    if latest_ingested_corpus is not None:
        context.add_metadata("corpus", latest_ingested_corpus)
        latest_filename = getattr(http_request.app.state, "latest_ingested_filename", None)
        if latest_filename:
            context.add_metadata("corpus_source", str(latest_filename))
        return

    corpus_path = _resolve_corpus_path(request)
    if corpus_path is None:
        return

    corpus = InMemoryCorpusStore.from_raw_path(corpus_path)
    context.add_metadata("corpus", corpus)
    context.add_metadata("corpus_path", str(corpus_path))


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
    
    try:
        # Create query object
        query = Query(
            id=str(uuid4()),
            text=request.query,
            parameters=request.parameters,
        )
        
        # Create execution context
        context = ExecutionContext(
            user_id=request.user_id,
            session_id=request.session_id,
        )
        context.add_metadata("request_id", getattr(http_request.state, "request_id", ""))
        context.add_metadata("response_id", getattr(http_request.state, "response_id", ""))

        # BM25 sparse / hybrid retrieval against ingested uploads (Elasticsearch)
        try:
            context.metadata["sparse_store"] = ElasticsearchSparseStore.from_settings()
        except Exception as exc:
            logger.warning("elasticsearch_sparse_store_unavailable", error=str(exc))

        _inject_corpus_if_available(request, context, http_request)
        
        # Execute query
        result = await query_pipeline.run(query, context)
        
        if not result.success:
            raise HTTPException(status_code=500, detail=result.error)
        
        generation_result = result.data
        if isinstance(generation_result, GenerationResult):
            response_text = generation_result.text
            citations = generation_result.citations
            response_metadata = {
                **result.metadata,
                **generation_result.metadata,
            }
        else:
            response_text = str(generation_result) if generation_result is not None else ""
            citations = []
            response_metadata = result.metadata
        
        return QueryResponse(
            query_id=query.id,
            request_id=getattr(http_request.state, "request_id", ""),
            response_id=getattr(http_request.state, "response_id", ""),
            response=response_text,
            citations=citations,
            metadata=response_metadata,
        )
        
    except Exception as e:
        logger.error("query_execution_failed", error=str(e), exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))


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
