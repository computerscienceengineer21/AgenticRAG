"""
Unit tests for ObservabilityManager.
"""

from unittest.mock import MagicMock, patch
import pytest
from opentelemetry.trace import SpanKind, StatusCode
from packages.observability.manager import ObservabilityManager, setup_observability
from packages.observability.config import ObservabilityConfig
from packages.observability.tracing.span_builder import SpanBuilder


@pytest.fixture
def mock_config():
    config = MagicMock(spec=ObservabilityConfig)
    config.tracing = MagicMock()
    config.tracing.enabled = True
    config.service_version = "1.0.0"
    config.privacy = MagicMock()
    config.privacy.redaction_policy = "MASK"
    config.privacy.sensitive_fields = []
    config.privacy.pii_patterns_enabled = False
    config.privacy.max_string_length = 1000
    config.tracing.capture_retrieved_chunks = True
    return config


@pytest.fixture
def mock_tracer_provider():
    return MagicMock()


@pytest.fixture
def mock_metrics_collector():
    collector = MagicMock()
    # Make async methods awaitable
    async def mock_async(*args, **kwargs):
        return None
    collector.record_latency.side_effect = mock_async
    collector.record_counter.side_effect = mock_async
    return collector


@pytest.fixture
def manager(mock_config, mock_tracer_provider, mock_metrics_collector):
    return ObservabilityManager(mock_config, mock_tracer_provider, mock_metrics_collector)


def test_get_tracer(manager, mock_tracer_provider):
    manager.get_tracer("test.scope")
    mock_tracer_provider.get_tracer.assert_called_once_with("test.scope", "1.0.0")


def test_span_context_manager(manager, mock_tracer_provider):
    mock_tracer = MagicMock()
    mock_tracer_provider.get_tracer.return_value = mock_tracer
    
    with manager.span("test_span", scope="test.scope") as sb:
        assert isinstance(sb, SpanBuilder)
    
    mock_tracer.start_as_current_span.assert_called_once()


def test_trace_agent_execution(manager, mock_tracer_provider):
    mock_tracer = MagicMock()
    mock_tracer_provider.get_tracer.return_value = mock_tracer
    
    with manager.trace_agent_execution(
        agent_name="TestAgent",
        agent_id="agent-1",
        execution_id="exec-1"
    ) as sb:
        pass
    
    mock_tracer.start_as_current_span.assert_called_once()
    # verify initial attributes via start_span call or sb.set
    args, kwargs = mock_tracer.start_as_current_span.call_args
    assert args[0] == "agent.TestAgent"


@pytest.mark.asyncio
async def test_log_llm_metrics(manager, mock_metrics_collector):
    await manager.log_llm_metrics(
        provider="openai",
        model="gpt-4",
        latency_ms=150.0,
        tokens=100,
        success=True
    )
    
    mock_metrics_collector.record_latency.assert_called_once()
    assert mock_metrics_collector.record_counter.call_count == 2


def test_log_retrieved_chunks(manager, mock_config):
    sb = MagicMock(spec=SpanBuilder)
    chunks = [
        {"id": "1", "score": 0.9, "source": "doc1", "content": "hello"}
    ]
    
    manager.log_retrieved_chunks(sb, chunks)
    
    sb.set_json.assert_called_once()
    sb.set.assert_called_with("rag.retrieval.num_results", 1)


def test_setup_observability_singleton():
    # Reset singleton for test
    import packages.observability.manager as manager_mod
    manager_mod._manager = None
    
    with patch("packages.observability.manager.build_tracer_provider"), \
         patch("packages.observability.manager.OTelMetricsCollector"), \
         patch("packages.observability.logging_setup.setup_logging"), \
         patch("packages.observability.instrumentation.instrument_agents"):
        
        m1 = setup_observability()
        m2 = setup_observability()
        assert m1 is m2
