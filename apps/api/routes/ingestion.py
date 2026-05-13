"""Ingestion endpoints."""

import structlog
from typing import Any, Dict, List
from uuid import uuid4

from fastapi import APIRouter, Depends, File, HTTPException, Request, UploadFile
from pydantic import BaseModel, Field

from packages.core.context import ExecutionContext
from packages.orchestration.orchestrator import GlobalOrchestrator

logger = structlog.get_logger(__name__)

router = APIRouter()


class IngestionRequest(BaseModel):
    """Ingestion request model."""

    documents: List[Dict[str, Any]] = Field(..., description="Documents to ingest")
    parameters: Dict[str, Any] = Field(default_factory=dict, description="Ingestion parameters")


class IngestionResponse(BaseModel):
    """Ingestion response model."""

    ingestion_id: str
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
        
        # Execute ingestion
        result = await orchestrator.execute_ingestion(request.documents, context)
        
        if not result.success:
            raise HTTPException(status_code=500, detail=result.error)
        
        ingestion_id = str(uuid4())
        
        return IngestionResponse(
            ingestion_id=ingestion_id,
            num_documents=len(request.documents),
            status="completed",
            metadata=result.metadata,
        )
        
    except Exception as e:
        logger.error("ingestion_failed", error=str(e), exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/ingest/upload")
async def upload_documents(
    files: List[UploadFile] = File(...),
    orchestrator: GlobalOrchestrator = Depends(get_orchestrator),
) -> IngestionResponse:
    """
    Upload and ingest documents.
    
    Args:
        files: Uploaded files
        orchestrator: Global orchestrator
        
    Returns:
        Ingestion response
    """
    logger.info("file_upload_received", num_files=len(files))
    
    try:
        # TODO: Process uploaded files
        # - Save files temporarily
        # - Extract content
        # - Create document objects
        
        documents = []
        for file in files:
            content = await file.read()
            # TODO: Process file content
            documents.append({
                "filename": file.filename,
                "content": content,
            })
        
        # Create execution context
        context = ExecutionContext()
        
        # Execute ingestion
        result = await orchestrator.execute_ingestion(documents, context)
        
        if not result.success:
            raise HTTPException(status_code=500, detail=result.error)
        
        ingestion_id = str(uuid4())
        
        return IngestionResponse(
            ingestion_id=ingestion_id,
            num_documents=len(documents),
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
