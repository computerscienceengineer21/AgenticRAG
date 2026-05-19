"""
Unit tests for observability configuration.
"""

import os
from unittest.mock import patch
import pytest
from packages.observability.config import (
    load_observability_config,
    ObservabilityConfig,
    TracingLevel,
)


def test_default_config():
    """Test that default config is loaded correctly."""
    config = load_observability_config()
    assert isinstance(config, ObservabilityConfig)
    assert config.service_name == "agentic-rag"
    assert config.tracing.enabled is True


def test_env_override():
    """Test that environment variables override defaults when no config file exists."""
    with patch.dict(os.environ, {"SERVICE_NAME": "test-service"}):
        # Pointing to a non-existent path forces it to use defaults
        config = load_observability_config(path="/non/existent/path.yaml")
        assert config.service_name == "test-service"


def test_invalid_config():
    """Test that invalid config raises validation error."""
    # Pydantic v2 will raise ValidationError if we pass invalid data
    with pytest.raises(Exception):
        ObservabilityConfig(tracing={"level": "invalid"})
