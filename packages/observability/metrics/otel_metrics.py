"""
OTel-backed MetricsCollector implementation.

Implements the platform's MetricsCollector ABC using OpenTelemetry metrics.
Metrics are exported to Phoenix via OTLP (same pipeline as traces).

Instruments created:
  - Counters   → record_counter()
  - Gauges     → record_gauge()   (implemented as UpDownCounter)
  - Histograms → record_histogram() / record_latency()
  - Accuracy   → record_accuracy() (histogram with [0,1] range)
"""

from __future__ import annotations

import structlog
from opentelemetry import metrics
from opentelemetry.sdk.resources import SERVICE_NAME, SERVICE_VERSION, Resource
from opentelemetry.sdk.metrics import MeterProvider
from opentelemetry.sdk.metrics.export import (
    PeriodicExportingMetricReader,
)

from packages.core.metrics import MetricsCollector
from packages.observability.config import ExporterProtocol, ObservabilityConfig

logger = structlog.get_logger(__name__)


class OTelMetricsCollector(MetricsCollector):
    """
    MetricsCollector backed by OpenTelemetry metrics SDK.

    Replaces InMemoryMetricsCollector in production.
    All metrics are exported to Phoenix via OTLP.
    """

    def __init__(self, config: ObservabilityConfig) -> None:
        """
        Args:
            config: Observability configuration.
        """
        self._config = config
        self._meter = self._build_meter(config)
        self._counters: dict[str, metrics.Counter] = {}
        self._gauges: dict[str, metrics.UpDownCounter] = {}
        self._histograms: dict[str, metrics.Histogram] = {}
        self.logger = logger.bind(component="otel_metrics")

    def _build_meter(self, config: ObservabilityConfig) -> metrics.Meter:
        """Build and configure the OTel meter."""
        try:
            exporter = self._build_exporter(config)
            reader = PeriodicExportingMetricReader(
                exporter,
                export_interval_millis=int(
                    config.metrics.export_interval_seconds * 1000
                ),
            )
            resource = Resource.create(
                {
                    SERVICE_NAME: config.service_name,
                    SERVICE_VERSION: config.service_version,
                    "deployment.environment": config.environment,
                    "rag.platform": "agentic-rag",
                }
            )
            provider = MeterProvider(metric_readers=[reader], resource=resource)
            metrics.set_meter_provider(provider)
            return provider.get_meter(
                config.service_name,
                schema_url="https://opentelemetry.io/schemas/1.11.0",
            )
        except Exception as exc:
            logger.warning("otel_meter_build_failed", error=str(exc))
            # Fall back to no-op meter
            return metrics.get_meter(config.service_name)

    def _build_exporter(self, config: ObservabilityConfig):
        """Build OTLP metrics exporter."""
        try:
            # Phoenix commonly accepts metrics over OTLP gRPC on 4317.
            # OTLP HTTP metrics on :6006 may return 405 in some Phoenix setups.
            if config.phoenix.exporter_protocol == ExporterProtocol.GRPC:
                from opentelemetry.exporter.otlp.proto.grpc.metric_exporter import (
                    OTLPMetricExporter as GRPCMetricExporter,
                )
                return GRPCMetricExporter(
                    endpoint=config.phoenix.otlp_grpc_endpoint,
                    insecure=config.phoenix.insecure,
                    timeout=int(config.phoenix.timeout_seconds),
                )

            from opentelemetry.exporter.otlp.proto.http.metric_exporter import (
                OTLPMetricExporter as HTTPMetricExporter,
            )
            return HTTPMetricExporter(
                endpoint=f"{config.phoenix.otlp_http_endpoint}/v1/metrics",
                timeout=int(config.phoenix.timeout_seconds),
            )
        except ImportError:
            logger.warning("otlp_metrics_exporter_not_available")
            raise

    def _get_counter(self, name: str) -> metrics.Counter:
        if name not in self._counters:
            self._counters[name] = self._meter.create_counter(
                name=name,
                description=f"Counter: {name}",
            )
        return self._counters[name]

    def _get_gauge(self, name: str) -> metrics.UpDownCounter:
        if name not in self._gauges:
            self._gauges[name] = self._meter.create_up_down_counter(
                name=name,
                description=f"Gauge: {name}",
            )
        return self._gauges[name]

    def _get_histogram(self, name: str, unit: str = "") -> metrics.Histogram:
        if name not in self._histograms:
            self._histograms[name] = self._meter.create_histogram(
                name=name,
                description=f"Histogram: {name}",
                unit=unit,
            )
        return self._histograms[name]

    async def record_counter(
        self,
        name: str,
        value: float = 1.0,
        tags: dict[str, str] | None = None,
    ) -> None:
        """Record a counter metric."""
        try:
            self._get_counter(name).add(int(value), attributes=tags or {})
        except Exception as exc:
            self.logger.debug("counter_record_failed", name=name, error=str(exc))

    async def record_gauge(
        self,
        name: str,
        value: float,
        tags: dict[str, str] | None = None,
    ) -> None:
        """Record a gauge metric."""
        try:
            self._get_gauge(name).add(value, attributes=tags or {})
        except Exception as exc:
            self.logger.debug("gauge_record_failed", name=name, error=str(exc))

    async def record_histogram(
        self,
        name: str,
        value: float,
        tags: dict[str, str] | None = None,
    ) -> None:
        """Record a histogram metric."""
        try:
            self._get_histogram(name).record(value, attributes=tags or {})
        except Exception as exc:
            self.logger.debug("histogram_record_failed", name=name, error=str(exc))

    async def record_latency(
        self,
        name: str,
        latency_ms: float,
        tags: dict[str, str] | None = None,
    ) -> None:
        """Record a latency metric (histogram in ms)."""
        try:
            self._get_histogram(name, unit="ms").record(
                latency_ms, attributes=tags or {}
            )
        except Exception as exc:
            self.logger.debug("latency_record_failed", name=name, error=str(exc))

    async def record_accuracy(
        self,
        name: str,
        accuracy: float,
        tags: dict[str, str] | None = None,
    ) -> None:
        """Record an accuracy metric (histogram in [0,1])."""
        if not 0.0 <= accuracy <= 1.0:
            raise ValueError("Accuracy must be between 0.0 and 1.0")
        try:
            self._get_histogram(name, unit="1").record(
                accuracy, attributes=tags or {}
            )
        except Exception as exc:
            self.logger.debug("accuracy_record_failed", name=name, error=str(exc))
