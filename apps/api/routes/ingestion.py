"""Ingestion endpoints."""

import structlog
from typing import Any, Dict, List, Optional
from uuid import uuid4

from fastapi import APIRouter, Depends, File, Form, HTTPException, Request, UploadFile
from pydantic import BaseModel, Field

from packages.core.context import ExecutionContext
from packages.ingestion.document_deletion import DocumentDeletionError, delete_document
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


class DocumentDeletionResponse(BaseModel):
    """Response after deleting an ingested document from retrieval stores."""

    document_id: str
    qdrant_deleted: int
    elasticsearch_deleted: int
    status: str = "deleted"


def _normalize_ingestion_documents(
    raw_documents: List[Dict[str, Any]],
    *,
    default_corpus_id: Optional[str] = None,
) -> List[Document]:
    documents: List[Document] = []
    for item in raw_documents:
        metadata = dict(item.get("metadata") or {})
        corpus_id = str(metadata.get("corpus_id") or default_corpus_id or uuid4())
        document_id = str(item.get("id") or metadata.get("document_id") or uuid4())
        metadata["corpus_id"] = corpus_id
        metadata["document_id"] = document_id
        documents.append(
            Document(
                id=document_id,
                content=str(item.get("content", "")),
                source=item.get("source"),
                metadata=metadata,
            )
        )
    return documents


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
        corpus_id = str(request.parameters.get("corpus_id") or uuid4())
        documents = _normalize_ingestion_documents(
            request.documents,
            default_corpus_id=corpus_id,
        )

        # Create execution context
        context = ExecutionContext()
        context.add_metadata("request_id", getattr(http_request.state, "request_id", ""))
        context.add_metadata("response_id", getattr(http_request.state, "response_id", ""))
        context.add_metadata("corpus_id", corpus_id)
        context.add_metadata("document_ids", [doc.id for doc in documents])
        
        # Execute ingestion
        result = await orchestrator.execute_ingestion(documents, context)
        
        if not result.success:
            raise HTTPException(status_code=500, detail=result.error)
        
        ingestion_id = str(uuid4())
        
        return IngestionResponse(
            ingestion_id=ingestion_id,
            request_id=getattr(http_request.state, "request_id", ""),
            response_id=getattr(http_request.state, "response_id", ""),
            num_documents=len(documents),
            status="completed",
            metadata={
                **dict(result.metadata or {}),
                "corpus_id": corpus_id,
                "document_ids": [doc.id for doc in documents],
            },
        )
        
    except Exception as e:
        logger.error("ingestion_failed", error=str(e), exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/ingest/upload", response_model=IngestionResponse)
async def upload_documents(
    http_request: Request,
    files: List[UploadFile] = File(...),
    corpus_id: Optional[str] = Form(None),
    document_id: Optional[str] = Form(None),
    orchestrator: GlobalOrchestrator = Depends(get_orchestrator),
) -> IngestionResponse:

    logger.info(
        "file_upload_received",
        num_files=len(files),
        filenames=[f.filename for f in files],
    )

    if not files:
        raise HTTPException(status_code=400, detail="No files provided")

    try:
        resolved_corpus_id = str(corpus_id or uuid4())

        documents: List[Document] = []
        document_records: List[Dict[str, Any]] = []
        single_file = len(files) == 1

        for upload in files:
            content = await upload.read()

            suffix = os.path.splitext(upload.filename or "")[1]
            with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
                tmp.write(content)
                temp_path = tmp.name

            # Honor an explicit document_id only when a single file is uploaded;
            # otherwise generate one per file.
            resolved_document_id = str(
                (document_id if single_file else None) or uuid4()
            )

            documents.append(
                Document(
                    id=resolved_document_id,
                    content="",
                    source=temp_path,
                    metadata={
                        "filename": upload.filename,
                        "content_type": upload.content_type,
                        "corpus_id": resolved_corpus_id,
                        "document_id": resolved_document_id,
                    },
                )
            )
            document_records.append(
                {
                    "document_id": resolved_document_id,
                    "filename": upload.filename,
                    "corpus_id": resolved_corpus_id,
                }
            )

        document_ids = [record["document_id"] for record in document_records]

        context = ExecutionContext()
        context.add_metadata("request_id", getattr(http_request.state, "request_id", ""))
        context.add_metadata("response_id", getattr(http_request.state, "response_id", ""))
        context.add_metadata("corpus_id", resolved_corpus_id)
        context.add_metadata("document_ids", document_ids)

        result = await orchestrator.execute_ingestion(documents, context)

        if not result.success:
            raise HTTPException(status_code=500, detail=result.error)

        ingestion_id = str(uuid4())

        return IngestionResponse(
            ingestion_id=ingestion_id,
            request_id=getattr(http_request.state, "request_id", ""),
            response_id=getattr(http_request.state, "response_id", ""),
            num_documents=len(documents),
            status="completed",
            metadata={
                **dict(result.metadata or {}),
                "corpus_id": resolved_corpus_id,
                # Backward-compatible single id (first document).
                "document_id": document_ids[0] if document_ids else None,
                "document_ids": document_ids,
                "documents": document_records,
            },
        )

    except HTTPException:
        raise
    except Exception as e:
        logger.error("file_upload_failed", error=str(e), exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))


@router.delete("/ingest/documents/{document_id}", response_model=DocumentDeletionResponse)
async def delete_ingested_document(document_id: str) -> DocumentDeletionResponse:
    """Delete all indexed chunks for a document from Qdrant and Elasticsearch."""
    normalized_id = str(document_id or "").strip()
    if not normalized_id:
        raise HTTPException(status_code=404, detail="Document not found")

    logger.info("document_deletion_requested", document_id=normalized_id)

    try:
        result = delete_document(normalized_id)
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except DocumentDeletionError as exc:
        logger.error("document_deletion_failed", document_id=normalized_id, error=str(exc))
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except Exception as exc:
        logger.error(
            "document_deletion_failed",
            document_id=normalized_id,
            error=str(exc),
            exc_info=True,
        )
        raise HTTPException(status_code=500, detail=str(exc)) from exc

    return DocumentDeletionResponse(
        document_id=result.document_id,
        qdrant_deleted=result.qdrant_deleted,
        elasticsearch_deleted=result.elasticsearch_deleted,
        status=result.status,
    )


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
