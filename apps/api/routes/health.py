"""Health check endpoints."""

from fastapi import APIRouter
from pydantic import BaseModel

router = APIRouter()


class HealthResponse(BaseModel):
    """Health check response."""

    status: str
    version: str


@router.get("/health", response_model=HealthResponse)
async def health_check() -> HealthResponse:
    """
    Health check endpoint.
    
    Returns:
        Health status
    """
    return HealthResponse(status="healthy", version="0.1.0")


@router.get("/ready")
async def readiness_check() -> dict:
    """
    Readiness check endpoint.
    
    Returns:
        Readiness status
    """
    # TODO: Check database connectivity
    # TODO: Check vector store connectivity
    # TODO: Check external service connectivity
    
    return {"status": "ready"}


@router.get("/live")
async def liveness_check() -> dict:
    """
    Liveness check endpoint.
    
    Returns:
        Liveness status
    """
    return {"status": "alive"}
