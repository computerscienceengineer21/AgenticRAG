"""
Prometheus-backed MetricsCollector implementation.

Exposes a /metrics HTTP endpoint for Prometheus scraping.
Can be used alongside OTelMetricsCollector or as a standalone backend.
"""

from __future__ import annotations

from typing import Dict, Optional

import structlog

from packages.core.metrics import MetricsCollector

logger = structlog.get_logger(__name__)


class PrometheusMetricsCollector(MetricsCollector):
    """
    MetricsCollector backed by prometheus_client.

    Exposes metrics at /metrics for Prometheus scraping.
    """

    def __init__(self, namespace: str = "agentic_rag") -> None:
        """
        Args:
            namespace: Prometheus metric namespace prefix.
        """
        self._namespace = namespace
        self._counters: Dict[str, object] = {}
        self._gauges: Dict[str, object] = {}
        self._histograms: Dict[str, object] = {}
        self.logger = logger.bind(component="prometheus_metrics")
        self._prometheus_available = self._check_prometheus()

    def _check_prometheus(self) -> bool:
        try:
            import prometheus_client  # noqa: F401
            return True
        except ImportError:
            self.logger.warning("prometheus_client_not_available")
            return False

    def _safe_name(self, name: str) -> str:
        """Convert metric name to valid Prometheus format."""
        return f"{self._namespace}_{name.replace('.', '_').replace('-', '_')}"

    def _get_counter(self, name: str):
        if name not in self._counters and self._prometheus_available:
            from prometheus_client import Counter
            self._counters[name] = Counter(
                self._safe_name(name),
                f"Counter metric: {name}",
                ["tag_key"],
            )
        return self._counters.get(name)

    def _get_gauge(self, name: str):
        if name not in self._gauges and self._prometheus_available:
            from prometheus_client import Gauge
            self._gauges[name] = Gauge(
                self._safe_name(name),
                f"Gauge metric: {name}",
            )
        return self._gauges.get(name)

    def _get_histogram(self, name: str):
        if name not in self._histograms and self._prometheus_available:
            from prometheus_client import Histogram
            self._histograms[name] = Histogram(
                self._safe_name(name),
                f"Histogram metric: {name}",
            )
        return self._histograms.get(name)

    async def record_counter(
        self,
        name: str,
        value: float = 1.0,
        tags: Optional[Dict[str, str]] = None,
    ) -> None:
        try:
            counter = self._get_counter(name)
            if counter:
                counter.inc(value)
        except Exception as exc:
            self.logger.debug("prometheus_counter_failed", name=name, error=str(exc))

    async def record_gauge(
        self,
        name: str,
        value: float,
        tags: Optional[Dict[str, str]] = None,
    ) -> None:
        try:
            gauge = self._get_gauge(name)
            if gauge:
                gauge.set(value)
        except Exception as exc:
            self.logger.debug("prometheus_gauge_failed", name=name, error=str(exc))

    async def record_histogram(
        self,
        name: str,
        value: float,
        tags: Optional[Dict[str, str]] = None,
    ) -> None:
        try:
            hist = self._get_histogram(name)
            if hist:
                hist.observe(value)
        except Exception as exc:
            self.logger.debug("prometheus_histogram_failed", name=name, error=str(exc))

    async def record_latency(
        self,
        name: str,
        latency_ms: float,
        tags: Optional[Dict[str, str]] = None,
    ) -> None:
        await self.record_histogram(name, latency_ms, tags)

    async def record_accuracy(
        self,
        name: str,
        accuracy: float,
        tags: Optional[Dict[str, str]] = None,
    ) -> None:
        if not 0.0 <= accuracy <= 1.0:
            raise ValueError("Accuracy must be between 0.0 and 1.0")
        await self.record_histogram(name, accuracy, tags)
