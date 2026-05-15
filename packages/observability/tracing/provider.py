"""
OTel TracerProvider factory — wired to Phoenix via OTLP.

Phoenix accepts standard OTLP traces on:
  - gRPC: port 4317
  - HTTP: port 4318

This module builds and registers the global OTel TracerProvider once at
startup.  All subsequent calls to opentelemetry.trace.get_tracer() will
return a tracer backed by this provider.

Design:
  - Called once from ObservabilityManager.setup().
  - Never called from business logic.
  - Graceful degradation: if Phoenix is unreachable, a NoOp provider is used.
"""

from __future__ import annotations

import structlog
from typing import Optional

from opentelemetry import trace
from opentelemetry.sdk.resources import Resource, SERVICE_NAME, SERVICE_VERSION
from opentelemetry.sdk.trace import TracerProvider as SdkTracerProvider
from opentelemetry.sdk.trace.export import (
    BatchSpanProcessor,
    ConsoleSpanExporter,
    SimpleSpanProcessor,
)
from opentelemetry.sdk.trace.sampling import (
    ALWAYS_ON,
    ALWAYS_OFF,
    ParentBased,
    TraceIdRatioBased,
)

from packages.observability.config import (
    ExporterProtocol,
    ObservabilityConfig,
    SamplingStrategy,
)

logger = structlog.get_logger(__name__)

# Module-level reference so we can shut down cleanly
_provider: Optional[SdkTracerProvider] = None


class TracerProvider:
    """
    Thin wrapper around the OTel SdkTracerProvider.

    Provides a named tracer for each component.
    """

    def __init__(self, sdk_provider: SdkTracerProvider) -> None:
        self._sdk = sdk_provider

    def get_tracer(self, name: str, version: str = "") -> trace.Tracer:
        """
        Get a named tracer.

        Args:
            name:    Instrumentation scope name (e.g. "rag.agent").
            version: Optional instrumentation scope version.

        Returns:
            OTel Tracer instance.
        """
        return self._sdk.get_tracer(name, version)

    def shutdown(self) -> None:
        """Flush and shut down all span processors."""
        self._sdk.shutdown()


def build_tracer_provider(config: ObservabilityConfig) -> TracerProvider:
    """
    Build and register the global OTel TracerProvider.

    Configures:
      - Resource attributes (service name, version, environment)
      - Sampler (always_on / always_off / ratio / parent_based)
      - OTLP exporter pointing at Phoenix
      - BatchSpanProcessor for production throughput

    Args:
        config: Observability configuration.

    Returns:
        TracerProvider wrapping the configured SDK provider.
    """
    global _provider

    resource = Resource.create(
        {
            SERVICE_NAME: config.service_name,
            SERVICE_VERSION: config.service_version,
            "deployment.environment": config.environment,
            "rag.platform": "agentic-rag",
        }
    )

    sampler = _build_sampler(config)
    sdk_provider = SdkTracerProvider(resource=resource, sampler=sampler)

    if config.tracing.enabled and config.phoenix.enabled:
        exporter = _build_exporter(config)
        if exporter is not None:
            processor = BatchSpanProcessor(
                exporter,
                max_export_batch_size=config.phoenix.max_export_batch_size,
                export_timeout_millis=int(config.phoenix.timeout_seconds * 1000),
                schedule_delay_millis=config.phoenix.export_interval_ms,
            )
            sdk_provider.add_span_processor(processor)
            logger.info(
                "otel_exporter_configured",
                protocol=config.phoenix.exporter_protocol.value,
                endpoint=(
                    config.phoenix.otlp_grpc_endpoint
                    if config.phoenix.exporter_protocol == ExporterProtocol.GRPC
                    else config.phoenix.otlp_http_endpoint
                ),
            )
        else:
            # Fallback: log spans to console in development
            if config.environment == "development":
                sdk_provider.add_span_processor(
                    SimpleSpanProcessor(ConsoleSpanExporter())
                )
                logger.warning("otel_using_console_exporter_fallback")
    else:
        logger.info("otel_tracing_disabled")

    # Register as global provider
    trace.set_tracer_provider(sdk_provider)
    _provider = sdk_provider

    logger.info(
        "tracer_provider_built",
        service=config.service_name,
        environment=config.environment,
        sampling=config.tracing.sampling_strategy.value,
    )

    return TracerProvider(sdk_provider)


def _build_sampler(config: ObservabilityConfig):
    """Build the OTel sampler from config."""
    strategy = config.tracing.sampling_strategy

    if strategy == SamplingStrategy.ALWAYS_ON:
        return ALWAYS_ON
    if strategy == SamplingStrategy.ALWAYS_OFF:
        return ALWAYS_OFF
    if strategy == SamplingStrategy.RATIO:
        return TraceIdRatioBased(config.tracing.sampling_ratio)
    if strategy == SamplingStrategy.PARENT_BASED:
        return ParentBased(root=TraceIdRatioBased(config.tracing.sampling_ratio))

    return ALWAYS_ON


def _build_exporter(config: ObservabilityConfig):
    """
    Build the OTLP span exporter.

    Returns None if the exporter cannot be built (missing deps, etc.).
    """
    protocol = config.phoenix.exporter_protocol

    try:
        if protocol == ExporterProtocol.GRPC:
            from opentelemetry.exporter.otlp.proto.grpc.trace_exporter import (
                OTLPSpanExporter,
            )
            return OTLPSpanExporter(
                endpoint=config.phoenix.otlp_grpc_endpoint,
                insecure=config.phoenix.insecure,
                timeout=int(config.phoenix.timeout_seconds),
            )

        # HTTP fallback
        try:
            from opentelemetry.exporter.otlp.proto.http.trace_exporter import (
                OTLPSpanExporter as HTTPSpanExporter,
            )
            return HTTPSpanExporter(
                endpoint=f"{config.phoenix.otlp_http_endpoint}/v1/traces",
                timeout=int(config.phoenix.timeout_seconds),
            )
        except ImportError:
            logger.warning("otlp_http_exporter_not_available")
            return None

    except Exception as exc:
        logger.error("otlp_exporter_build_failed", error=str(exc))
        return None


def shutdown_tracer_provider() -> None:
    """Flush and shut down the global tracer provider."""
    global _provider
    if _provider is not None:
        _provider.shutdown()
        logger.info("tracer_provider_shutdown")
        _provider = None
