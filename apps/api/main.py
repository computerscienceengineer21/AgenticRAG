"""
FastAPI application entry point.

Observability is bootstrapped in the lifespan context manager
before any request is served.  All subsequent requests are
automatically traced via RequestTracingMiddleware.
"""

from __future__ import annotations

# Load environment variables BEFORE any other imports
from dotenv import load_dotenv
load_dotenv()

import structlog
import asyncio
from contextlib import asynccontextmanager
from typing import AsyncGenerator
from packages.observability.middleware import instrument_fastapi
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from apps.api.routes import health, ingestion, query
from packages.infrastructure.di_container import get_injector
from packages.observability.config import load_observability_config
from packages.observability.manager import setup_observability
from packages.retrieval.model_prewarm import prewarm_models
from packages.shared.config import get_settings

logger = structlog.get_logger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncGenerator[None, None]:
    """
    Application lifespan manager.

    Startup order:
      1. Load observability config
      2. Bootstrap OTel TracerProvider → Phoenix
      3. Apply FastAPI instrumentation
      4. Initialise DI container (wires Phoenix TraceManager + OTel Metrics)
      5. Register agents with orchestrator

    Shutdown:
      1. Flush pending spans and metrics
      2. Shut down tracer provider
    """
    logger.info("application_starting")

    # ---- 3. DI container -----------------------------------------------
    injector = get_injector()
    app.state.injector = injector

    settings = get_settings()
    if settings.api.prewarm_models:
        try:
            prewarm_summary = await asyncio.to_thread(
                prewarm_models,
                embedding_model="BAAI/bge-m3",
            )
            app.state.model_prewarm = prewarm_summary
        except Exception as exc:
            logger.warning("model_prewarm_failed", error=str(exc))

    logger.info("application_started")

    yield

    logger.info("application_shutting_down")
    app.state.obs_manager.shutdown()
    logger.info("application_shutdown_complete")



def create_app() -> FastAPI:
    """
    Create and configure the FastAPI application.

    Returns:
        Configured FastAPI application.
    """
    settings = get_settings()

    obs_config = load_observability_config()
    obs_manager = setup_observability(obs_config)

    app = FastAPI(
        title=settings.app_name,
        version=settings.app_version,
        description="Enterprise Agentic RAG Platform",
        lifespan=lifespan,
    )

    app.state.obs_manager = obs_manager

    # CORS middleware
    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.api.allowed_origins,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    # Observability middleware
    instrument_fastapi(app, obs_manager)

    # Include routers
    app.include_router(health.router, prefix="/api/v1", tags=["health"])
    app.include_router(query.router, prefix="/api/v1", tags=["query"])
    app.include_router(ingestion.router, prefix="/api/v1", tags=["ingestion"])

    # Global exception handler
    @app.exception_handler(Exception)
    async def global_exception_handler(request, exc):
        logger.error("unhandled_exception", error=str(exc), exc_info=True)
        return JSONResponse(
            status_code=500,
            content={"detail": "Internal server error"},
        )

    return app


# Create app instance
app = create_app()


if __name__ == "__main__":
    import uvicorn

    settings = get_settings()
    uvicorn.run(
        "apps.api.main:app",
        host=settings.api.host,
        port=settings.api.port,
        reload=settings.api.reload,
    )
