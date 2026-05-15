"""
Unit tests for SpanBuilder.
"""

from unittest.mock import MagicMock, patch
import pytest
from opentelemetry.trace import Span, StatusCode, SpanKind
from packages.observability.tracing.span_builder import SpanBuilder, start_span
from packages.observability.privacy import Redactor


@pytest.fixture
def mock_span():
    return MagicMock(spec=Span)


@pytest.fixture
def mock_redactor():
    return MagicMock(spec=Redactor)


def test_span_builder_set(mock_span):
    builder = SpanBuilder(mock_span)
    builder.set("test_key", "test_value")
    mock_span.set_attribute.assert_called_once_with("test_key", "test_value")


def test_span_builder_set_with_redactor(mock_span, mock_redactor):
    mock_redactor.redact.return_value = "[REDACTED]"
    builder = SpanBuilder(mock_span, redactor=mock_redactor)
    
    builder.set("sensitive_key", "secret")
    mock_redactor.redact.assert_called_once_with("sensitive_key", "secret")
    mock_span.set_attribute.assert_called_once_with("sensitive_key", "[REDACTED]")


def test_span_builder_set_drop_policy(mock_span, mock_redactor):
    mock_redactor.redact.return_value = None
    builder = SpanBuilder(mock_span, redactor=mock_redactor)
    
    builder.set("dropped_key", "value")
    mock_span.set_attribute.assert_not_called()


def test_span_builder_set_json(mock_span):
    builder = SpanBuilder(mock_span)
    builder.set_json("json_key", {"a": 1, "b": [1, 2]})
    
    # Value is serialised to JSON string
    args, _ = mock_span.set_attribute.call_args
    assert args[0] == "json_key"
    import json
    assert json.loads(args[1]) == {"a": 1, "b": [1, 2]}


def test_span_builder_set_error(mock_span):
    builder = SpanBuilder(mock_span)
    exc = ValueError("test error")
    builder.set_error(exc)
    
    mock_span.record_exception.assert_called_once_with(exc)
    mock_span.set_status.assert_called_once()
    status_args = mock_span.set_status.call_args[0]
    assert status_args[0] == StatusCode.ERROR
    assert "test error" in status_args[1]


def test_span_builder_set_ok(mock_span):
    builder = SpanBuilder(mock_span)
    builder.set_ok()
    mock_span.set_status.assert_called_once_with(StatusCode.OK)


def test_span_builder_add_event(mock_span):
    builder = SpanBuilder(mock_span)
    builder.add_event("test_event", {"attr1": "val1"})
    mock_span.add_event.assert_called_once_with("test_event", attributes={"attr1": "val1"})


def test_span_builder_context_manager_success(mock_span):
    with SpanBuilder(mock_span) as sb:
        sb.set("key", "value")
    
    mock_span.set_attribute.assert_called_with("key", "value")
    mock_span.set_status.assert_called_with(StatusCode.OK)


def test_span_builder_context_manager_error(mock_span):
    exc = ValueError("boom")
    with pytest.raises(ValueError):
        with SpanBuilder(mock_span) as sb:
            raise exc
    
    mock_span.record_exception.assert_called_with(exc)
    # The __exit__ calls set_error which calls set_status(ERROR, ...)
    mock_span.set_status.assert_called()
    assert mock_span.set_status.call_args[0][0] == StatusCode.ERROR


def test_start_span_context_manager():
    mock_tracer = MagicMock()
    mock_span_context = MagicMock()
    mock_tracer.start_as_current_span.return_value.__enter__.return_value = mock_span_context
    
    with start_span(mock_tracer, "test_span", attributes={"initial": "val"}) as sb:
        assert isinstance(sb, SpanBuilder)
        # Check if initial attributes were set
        mock_span_context.set_attribute.assert_called_with("initial", "val")
    
    mock_tracer.start_as_current_span.assert_called_once_with("test_span", kind=SpanKind.INTERNAL)
