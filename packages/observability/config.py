"""
Observability configuration — YAML/env-driven, Pydantic v2.

All observability behaviour is controlled here.
No tracing logic lives in this file.
"""

from __future__ import annotations

from enum import Enum
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, List, Optional

import yaml
from pydantic import BaseModel, ConfigDict, Field


class TracingLevel(str, Enum):
    """Granularity of span creation."""

    OFF = "off"          # No spans created
    MINIMAL = "minimal"  # Root spans only (agent / pipeline level)
    STANDARD = "standard"  # Root + major child spans (tool, retrieval, LLM)
    VERBOSE = "verbose"  # All spans including internal helpers


class SamplingStrategy(str, Enum):
    """Trace sampling strategy."""

    ALWAYS_ON = "always_on"
    ALWAYS_OFF = "always_off"
    RATIO = "ratio"          # Sample a fraction of traces
    PARENT_BASED = "parent_based"


class RedactionPolicy(str, Enum):
    """How to handle sensitive fields."""

    NONE = "none"        # Log everything (dev only)
    MASK = "mask"        # Replace with [REDACTED]
    HASH = "hash"        # Replace with SHA-256 hash
    DROP = "drop"        # Omit the field entirely


# ---------------------------------------------------------------------------
# Sub-configs
# ---------------------------------------------------------------------------


class PhoenixConfig(BaseModel):
    """Arize Phoenix connection settings."""

    model_config = ConfigDict(extra="forbid")

    enabled: bool = True
    collector_endpoint: str = "http://localhost:6006"
    project_name: str = "agentic-rag"
    # Phoenix uses OTLP under the hood; this is the gRPC endpoint
    otlp_endpoint: str = "http://localhost:4317"
    # HTTP OTLP endpoint (alternative to gRPC)
    otlp_http_endpoint: str = "http://localhost:4318"
    use_grpc: bool = True
    timeout_seconds: float = 10.0
    max_export_batch_size: int = 512
    export_interval_ms: int = 5000


class TracingConfig(BaseModel):
    """Distributed tracing configuration."""

    model_config = ConfigDict(extra="forbid")

    enabled: bool = True
    level: TracingLevel = TracingLevel.STANDARD
    sampling_strategy: SamplingStrategy = SamplingStrategy.ALWAYS_ON
    sampling_ratio: float = Field(default=1.0, ge=0.0, le=1.0)

    # Which pipeline stages to instrument
    instrument_agents: bool = True
    instrument_tools: bool = True
    instrument_llm_calls: bool = True
    instrument_retrieval: bool = True
    instrument_reranking: bool = True
    instrument_ingestion: bool = True
    instrument_generation: bool = True
    instrument_evaluation: bool = True
    instrument_orchestrator: bool = True

    # Payload capture (can be expensive)
    capture_inputs: bool = True
    capture_outputs: bool = True
    capture_prompts: bool = True
    capture_retrieved_chunks: bool = True
    max_payload_chars: int = Field(default=4096, ge=0)


class MetricsConfig(BaseModel):
    """Metrics collection configuration."""

    model_config = ConfigDict(extra="forbid")

    enabled: bool = True
    export_interval_seconds: float = 60.0
    # Prometheus scrape endpoint
    prometheus_port: int = 9090
    expose_prometheus: bool = True


class PrivacyConfig(BaseModel):
    """Privacy and data redaction configuration."""

    model_config = ConfigDict(extra="forbid")

    redaction_policy: RedactionPolicy = RedactionPolicy.MASK

    # Field names that should always be redacted (case-insensitive)
    sensitive_fields: List[str] = Field(
        default=[
            "api_key", "password", "token", "secret", "authorization",
            "email", "phone", "ssn", "credit_card",
        ]
    )

    # Regex patterns for PII detection in string values
    pii_patterns_enabled: bool = True

    # Whether to log raw user queries (may contain PII)
    log_user_queries: bool = True

    # Whether to log raw LLM responses
    log_llm_responses: bool = True

    # Maximum length of any logged string value
    max_string_length: int = 2000


class EvaluationConfig(BaseModel):
    """Evaluation pipeline configuration."""

    model_config = ConfigDict(extra="forbid")

    enabled: bool = True

    # Which evaluators to run automatically on production traces
    auto_evaluate_retrieval_relevance: bool = False
    auto_evaluate_hallucination: bool = False
    auto_evaluate_faithfulness: bool = False

    # Batch evaluation settings
    batch_size: int = 50
    evaluation_concurrency: int = 4

    # Dataset generation from production traces
    auto_generate_datasets: bool = False
    dataset_sample_rate: float = Field(default=0.1, ge=0.0, le=1.0)
    dataset_storage_path: str = "./data/evaluation_datasets"


class ExperimentConfig(BaseModel):
    """Experiment tracking configuration."""

    model_config = ConfigDict(extra="forbid")

    enabled: bool = True
    storage_path: str = "./data/experiments"
    auto_tag_versions: bool = True


# ---------------------------------------------------------------------------
# Root config
# ---------------------------------------------------------------------------


class ObservabilityConfig(BaseModel):
    """
    Root observability configuration.

    Loaded from YAML at startup; controls every aspect of
    observability behaviour without touching source code.
    """

    model_config = ConfigDict(extra="forbid")

    phoenix: PhoenixConfig = Field(default_factory=PhoenixConfig)
    tracing: TracingConfig = Field(default_factory=TracingConfig)
    metrics: MetricsConfig = Field(default_factory=MetricsConfig)
    privacy: PrivacyConfig = Field(default_factory=PrivacyConfig)
    evaluation: EvaluationConfig = Field(default_factory=EvaluationConfig)
    experiment: ExperimentConfig = Field(default_factory=ExperimentConfig)

    # Service identity (injected into all spans)
    service_name: str = "agentic-rag"
    service_version: str = "0.1.0"
    environment: str = "development"  # development | staging | production


def load_observability_config(path: Optional[str] = None) -> ObservabilityConfig:
    """
    Load ObservabilityConfig from a YAML file.

    Falls back to defaults if the file does not exist.

    Args:
        path: Path to YAML config file.

    Returns:
        ObservabilityConfig instance.
    """
    if path is None:
        default_path = (
            Path(__file__).parent.parent.parent / "configs" / "observability.yaml"
        )
        path = str(default_path)

    config_path = Path(path)
    if config_path.exists():
        with open(config_path) as f:
            data: Dict[str, Any] = yaml.safe_load(f) or {}
        return ObservabilityConfig(**data)

    return ObservabilityConfig()


@lru_cache(maxsize=1)
def get_observability_config() -> ObservabilityConfig:
    """Return cached global observability config."""
    return load_observability_config()
