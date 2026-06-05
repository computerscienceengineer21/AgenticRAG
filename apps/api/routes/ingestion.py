"""Ingestion endpoints."""

import structlog
from typing import Any, Dict, List,Annotated
from uuid import uuid4

from fastapi import APIRouter, Depends, File, HTTPException, Request, UploadFile
from pydantic import BaseModel, Field

from packages.core.context import ExecutionContext
from packages.orchestration.orchestrator import GlobalOrchestrator
import os
import tempfile
from packages.shared.types import Document

logger = structlog.get_logger(__name__)

router = APIRouter()


class IngestionRequest(BaseModel):
    """Ingestion request model."""

    documents: List[Dict[str, Any]] = Field(..., description="Documents to ingest")
    parameters: Dict[str, Any] = Field(default_factory=dict, description="Ingestion parameters")


class IngestionResponse(BaseModel):
    """Ingestion response model."""

    ingestion_id: str
    request_id: str
    response_id: str
    num_documents: int
    status: str
    metadata: Dict[str, Any] = Field(default_factory=dict)


def get_orchestrator(request: Request) -> GlobalOrchestrator:
    """Get orchestrator from DI container."""
    injector = request.app.state.injector
    return injector.get(GlobalOrchestrator)


@router.post("/ingest", response_model=IngestionResponse)
async def ingest_documents(
    request: IngestionRequest,
    http_request: Request,
    orchestrator: GlobalOrchestrator = Depends(get_orchestrator),
) -> IngestionResponse:
    """
    Ingest documents into the system.
    
    Args:
        request: Ingestion request
        orchestrator: Global orchestrator
        
    Returns:
        Ingestion response
    """
    logger.info("ingestion_request_received", num_documents=len(request.documents))
    
    try:
        # Create execution context
        context = ExecutionContext()
        context.add_metadata("request_id", getattr(http_request.state, "request_id", ""))
        context.add_metadata("response_id", getattr(http_request.state, "response_id", ""))
        
        # Execute ingestion
        result = await orchestrator.execute_ingestion(request.documents, context)
        
        if not result.success:
            raise HTTPException(status_code=500, detail=result.error)
        
        ingestion_id = str(uuid4())
        
        return IngestionResponse(
            ingestion_id=ingestion_id,
            request_id=getattr(http_request.state, "request_id", ""),
            response_id=getattr(http_request.state, "response_id", ""),
            num_documents=len(request.documents),
            status="completed",
            metadata=result.metadata,
        )
        
    except Exception as e:
        logger.error("ingestion_failed", error=str(e), exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/ingest/upload", response_model=IngestionResponse)
async def upload_documents(
    http_request: Request,
    file: UploadFile = File(...),
    orchestrator: GlobalOrchestrator = Depends(get_orchestrator),
) -> IngestionResponse:

    logger.info("file_upload_received", filename=file.filename)

    try:
        content = await file.read()

        suffix = os.path.splitext(file.filename)[1]

        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
            tmp.write(content)
            temp_path = tmp.name

        documents = [
            Document(
                id=str(uuid4()),
                content="",
                source=temp_path,
                metadata={
                    "filename": file.filename,
                    "content_type": file.content_type,
                },
            )
           ]

        context = ExecutionContext()
        context.add_metadata("request_id", getattr(http_request.state, "request_id", ""))
        context.add_metadata("response_id", getattr(http_request.state, "response_id", ""))

        result = await orchestrator.execute_ingestion(documents, context)

        if not result.success:
            raise HTTPException(status_code=500, detail=result.error)

        latest_corpus = context.get_metadata("corpus")
        if latest_corpus is not None:
            http_request.app.state.latest_ingested_corpus = latest_corpus
            http_request.app.state.latest_ingested_filename = file.filename

        ingestion_id = str(uuid4())

        return IngestionResponse(
            ingestion_id=ingestion_id,
            request_id=getattr(http_request.state, "request_id", ""),
            response_id=getattr(http_request.state, "response_id", ""),
            num_documents=1,
            status="completed",
            metadata=result.metadata,
        )

    except Exception as e:
        logger.error("file_upload_failed", error=str(e), exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))

@router.get("/ingest/{ingestion_id}")
async def get_ingestion_status(ingestion_id: str) -> Dict[str, Any]:
    """
    Get ingestion status.
    
    Args:
        ingestion_id: Ingestion identifier
        
    Returns:
        Ingestion status
    """
    # TODO: Implement ingestion status tracking
    return {
        "ingestion_id": ingestion_id,
        "status": "completed",
    }
