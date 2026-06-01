"""
FastAPI observability middleware.

Provides:
  - RequestTracingMiddleware: Creates a root span per HTTP request,
    propagates W3C traceparent headers, attaches request metadata.
  - instrument_fastapi(): One-call setup for FastAPI auto-instrumentation.

Design:
  - Middleware never crashes the request — all tracing is best-effort.
  - Sensitive headers (Authorization, Cookie) are never logged.
  - Trace context is propagated from incoming W3C traceparent headers.
"""

from __future__ import annotations

import os
import time
from collections.abc import Callable
from uuid import uuid4

import structlog
from fastapi import FastAPI, Request, Response
from opentelemetry.instrumentation.fastapi import FastAPIInstrumentor
from opentelemetry.trace import SpanKind
from starlette.middleware.base import BaseHTTPMiddleware
from starlette.types import ASGIApp

from packages.observability.attributes import SpanAttributes
from packages.observability.manager import ObservabilityManager

logger = structlog.get_logger(__name__)

# Headers that must never be logged
_SENSITIVE_HEADERS = frozenset(
    {"authorization", "cookie", "set-cookie", "x-api-key", "x-auth-token"}
)


class RequestTracingMiddleware(BaseHTTPMiddleware):
    """
    ASGI middleware that creates a root span for every HTTP request.

    Attaches:
      - HTTP method, path, status code
      - Request ID (from X-Request-ID header or generated)
      - User ID (from X-User-ID header if present)
      - Latency
      - Trace context propagated from incoming headers

    Usage::

        app.add_middleware(
            RequestTracingMiddleware,
            obs_manager=observability_manager,
        )
    """

    def __init__(
        self,
        app: ASGIApp,
        obs_manager: ObservabilityManager,
    ) -> None:
        super().__init__(app)
        self._obs = obs_manager

    async def dispatch(self, request: Request, call_next: Callable) -> Response:
        """Process request with tracing."""
        if not self._obs.config.tracing.enabled:
            return await call_next(request)

        # Skip health check endpoints to reduce noise
        if request.url.path in ("/api/v1/health", "/api/v1/live", "/api/v1/ready"):
            return await call_next(request)

        # Extract incoming trace context (W3C traceparent)
        from opentelemetry import context as otel_context

        from packages.observability.tracing.context import extract_context_from_headers

        incoming_ctx = extract_context_from_headers(dict(request.headers))
        token = otel_context.attach(incoming_ctx)

        request_id = request.headers.get("x-request-id") or str(uuid4())
        response_id = str(uuid4())
        user_id = request.headers.get("x-user-id", "")
        request.state.request_id = request_id
        request.state.response_id = response_id

        t0 = time.perf_counter()
        status_code = 500

        try:
            with self._obs.span(
                name=f"http.{request.method.lower()}.{request.url.path}",
                kind=SpanKind.SERVER,
                scope="rag.http",
                attributes={
                    "http.method": request.method,
                    "http.url": str(request.url.path),
                    "http.scheme": request.url.scheme,
                    SpanAttributes.REQUEST_ID: request_id,
                    SpanAttributes.USER_ID: user_id,
                },
            ) as sb:
                try:
                    response = await call_next(request)
                    status_code = response.status_code
                    latency_ms = (time.perf_counter() - t0) * 1000

                    sb.set("http.status_code", status_code)
                    sb.set("http.latency_ms", round(latency_ms, 2))

                    if status_code >= 400:
                        sb.set(SpanAttributes.ERROR_TYPE, f"HTTP_{status_code}")

                    response.headers["x-request-id"] = request_id
                    response.headers["x-response-id"] = response_id
                    return response

                except Exception as exc:
                    latency_ms = (time.perf_counter() - t0) * 1000
                    sb.set("http.status_code", 500)
                    sb.set("http.latency_ms", round(latency_ms, 2))
                    sb.set_error(exc)
                    raise

        finally:
            otel_context.detach(token)


def instrument_fastapi(
    app: FastAPI,
    obs_manager: ObservabilityManager,
    excluded_urls: str | None = None,
) -> None:
    """
    Apply all observability instrumentation to a FastAPI app.

    Adds:
      1. OTel FastAPI auto-instrumentation (spans for all routes)
      2. RequestTracingMiddleware (custom RAG-aware root spans)

    Args:
        app:           FastAPI application instance.
        obs_manager:   ObservabilityManager (must be initialised).
        excluded_urls: Comma-separated URL patterns to exclude from tracing.

    Call this in the FastAPI lifespan after setup_observability()::

        @asynccontextmanager
        async def lifespan(app):
            manager = setup_observability()
            instrument_fastapi(app, manager)
            yield
            manager.shutdown()
    """
    if not obs_manager.config.tracing.instrument_fastapi:
        logger.info("fastapi_instrumentation_disabled")
        return

    # 1. OTel auto-instrumentation
    try:
        FastAPIInstrumentor.instrument_app(
            app,
            excluded_urls=excluded_urls or "health,live,ready,metrics",
        )
        logger.info("fastapi_otel_instrumentation_applied")
    except Exception as exc:
        logger.warning("fastapi_otel_instrumentation_failed", error=str(exc))

    # 2. Custom request middleware
    #
    # By default we keep a single HTTP entry span source (FastAPI OTel
    # auto-instrumentation) to avoid duplicate root spans such as:
    #   - "POST /api/v1/ingest/upload"
    #   - "http.post./api/v1/ingest/upload"
    #
    # Set OBS_ENABLE_REQUEST_TRACING_MIDDLEWARE=true to opt back in.
    enable_request_tracing_mw = (
        os.environ.get("OBS_ENABLE_REQUEST_TRACING_MIDDLEWARE", "false").lower() == "true"
    )
    if enable_request_tracing_mw:
        app.add_middleware(RequestTracingMiddleware, obs_manager=obs_manager)
        logger.info("request_tracing_middleware_added")
    else:
        logger.info("request_tracing_middleware_disabled_to_avoid_duplicate_http_spans")
