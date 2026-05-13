"""Metrics collection and emission."""

import structlog
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Dict, Optional
from uuid import UUID

logger = structlog.get_logger(__name__)


@dataclass
class Metric:
    """
    Metric data structure.
    
    Attributes:
        name: Metric name
        value: Metric value
        tags: Metric tags for filtering
        timestamp: Metric timestamp
        unit: Metric unit
    """

    name: str
    value: float
    tags: Dict[str, str] = field(default_factory=dict)
    timestamp: datetime = field(default_factory=datetime.utcnow)
    unit: Optional[str] = None


class MetricsCollector(ABC):
    """
    Abstract base class for metrics collection.
    
    Implementations can send metrics to various backends:
    - Prometheus
    - StatsD
    - CloudWatch
    - Custom backends
    """

    @abstractmethod
    async def record_counter(
        self,
        name: str,
        value: float = 1.0,
        tags: Optional[Dict[str, str]] = None,
    ) -> None:
        """
        Record a counter metric.
        
        Args:
            name: Metric name
            value: Counter value
            tags: Optional tags
        """
        raise NotImplementedError

    @abstractmethod
    async def record_gauge(
        self,
        name: str,
        value: float,
        tags: Optional[Dict[str, str]] = None,
    ) -> None:
        """
        Record a gauge metric.
        
        Args:
            name: Metric name
            value: Gauge value
            tags: Optional tags
        """
        raise NotImplementedError

    @abstractmethod
    async def record_histogram(
        self,
        name: str,
        value: float,
        tags: Optional[Dict[str, str]] = None,
    ) -> None:
        """
        Record a histogram metric.
        
        Args:
            name: Metric name
            value: Histogram value
            tags: Optional tags
        """
        raise NotImplementedError

    @abstractmethod
    async def record_latency(
        self,
        name: str,
        latency_ms: float,
        tags: Optional[Dict[str, str]] = None,
    ) -> None:
        """
        Record a latency metric.
        
        Args:
            name: Metric name
            latency_ms: Latency in milliseconds
            tags: Optional tags
        """
        raise NotImplementedError

    @abstractmethod
    async def record_accuracy(
        self,
        name: str,
        accuracy: float,
        tags: Optional[Dict[str, str]] = None,
    ) -> None:
        """
        Record an accuracy metric.
        
        Args:
            name: Metric name
            accuracy: Accuracy value (0.0 to 1.0)
            tags: Optional tags
        """
        raise NotImplementedError


class InMemoryMetricsCollector(MetricsCollector):
    """
    In-memory metrics collector for testing and development.
    
    Stores metrics in memory without external dependencies.
    """

    def __init__(self) -> None:
        """Initialize in-memory collector."""
        self.metrics: list[Metric] = []
        self.logger = logger.bind(collector="in_memory")

    async def record_counter(
        self,
        name: str,
        value: float = 1.0,
        tags: Optional[Dict[str, str]] = None,
    ) -> None:
        """Record counter metric."""
        metric = Metric(name=name, value=value, tags=tags or {}, unit="count")
        self.metrics.append(metric)
        self.logger.debug("counter_recorded", name=name, value=value)

    async def record_gauge(
        self,
        name: str,
        value: float,
        tags: Optional[Dict[str, str]] = None,
    ) -> None:
        """Record gauge metric."""
        metric = Metric(name=name, value=value, tags=tags or {}, unit="gauge")
        self.metrics.append(metric)
        self.logger.debug("gauge_recorded", name=name, value=value)

    async def record_histogram(
        self,
        name: str,
        value: float,
        tags: Optional[Dict[str, str]] = None,
    ) -> None:
        """Record histogram metric."""
        metric = Metric(name=name, value=value, tags=tags or {}, unit="histogram")
        self.metrics.append(metric)
        self.logger.debug("histogram_recorded", name=name, value=value)

    async def record_latency(
        self,
        name: str,
        latency_ms: float,
        tags: Optional[Dict[str, str]] = None,
    ) -> None:
        """Record latency metric."""
        metric = Metric(name=name, value=latency_ms, tags=tags or {}, unit="ms")
        self.metrics.append(metric)
        self.logger.debug("latency_recorded", name=name, latency_ms=latency_ms)

    async def record_accuracy(
        self,
        name: str,
        accuracy: float,
        tags: Optional[Dict[str, str]] = None,
    ) -> None:
        """Record accuracy metric."""
        if not 0.0 <= accuracy <= 1.0:
            raise ValueError("Accuracy must be between 0.0 and 1.0")
        metric = Metric(name=name, value=accuracy, tags=tags or {}, unit="accuracy")
        self.metrics.append(metric)
        self.logger.debug("accuracy_recorded", name=name, accuracy=accuracy)

    def get_metrics(self, name: Optional[str] = None) -> list[Metric]:
        """
        Get recorded metrics.
        
        Args:
            name: Optional metric name filter
            
        Returns:
            List of metrics
        """
        if name:
            return [m for m in self.metrics if m.name == name]
        return self.metrics

    def clear(self) -> None:
        """Clear all recorded metrics."""
        self.metrics.clear()
        self.logger.info("metrics_cleared")
