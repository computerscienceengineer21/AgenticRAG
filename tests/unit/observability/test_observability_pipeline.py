"""
End-to-end integration test for the observability pipeline.
"""

import pytest
import asyncio
from opentelemetry import trace
from opentelemetry.sdk.trace import TracerProvider as SdkTracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

from packages.observability.manager import ObservabilityManager
from packages.observability.config import ObservabilityConfig
from packages.observability.tracing.provider import TracerProvider
from packages.observability.decorators import trace_pipeline, trace_agent, trace_llm
from packages.observability.attributes import SpanAttributes


@pytest.fixture
def in_memory_manager():
    # Setup a real SDK provider with in-memory exporter
    config = ObservabilityConfig()
    config.tracing.enabled = True
    config.phoenix.enabled = True
    
    sdk_provider = SdkTracerProvider()
    exporter = InMemorySpanExporter()
    sdk_provider.add_span_processor(SimpleSpanProcessor(exporter))
    
    tracer_provider = TracerProvider(sdk_provider)
    metrics_collector = MagicMock() # We don't care about metrics here
    
    manager = ObservabilityManager(config, tracer_provider, metrics_collector)
    return manager, exporter


from unittest.mock import MagicMock

@pytest.mark.asyncio
async def test_full_pipeline_trace(in_memory_manager):
    manager, exporter = in_memory_manager
    
    # Mock the global manager for decorators
    with patch("packages.observability.decorators._get_manager", return_value=manager):
        
        @trace_pipeline(name="e2e_pipeline")
        async def run_pipeline(query):
            return await run_agent(query)
            
        @trace_agent(name="E2EAgent")
        async def run_agent(query):
            return await call_llm(query)
            
        @trace_llm(provider="test_prov", model="test_mod")
        async def call_llm(prompt):
            return MagicMock(content="answer", tokens_used=10, success=True)

        # Execute
        await run_pipeline("Hello")
        
        # Verify spans
        spans = exporter.get_finished_spans()
        assert len(spans) == 3
        
        # Spans should be: pipeline (root) -> agent -> llm
        # But in-memory exporter gives them in finish order? 
        # Usually children finish first.
        
        span_names = [s.name for s in spans]
        assert "pipeline.e2e_pipeline" in span_names
        assert "agent.E2EAgent" in span_names
        assert "llm.test_prov.test_mod" in span_names
        
        # Check parent-child relationships
        pipeline_span = next(s for s in spans if s.name == "pipeline.e2e_pipeline")
        agent_span = next(s for s in spans if s.name == "agent.E2EAgent")
        llm_span = next(s for s in spans if s.name == "llm.test_prov.test_mod")
        
        assert agent_span.parent.span_id == pipeline_span.context.span_id
        assert llm_span.parent.span_id == agent_span.context.span_id
        
        # Check attributes
        assert pipeline_span.attributes[SpanAttributes.PIPELINE_NAME] == "e2e_pipeline"
        assert agent_span.attributes[SpanAttributes.AGENT_NAME] == "E2EAgent"
        assert llm_span.attributes[SpanAttributes.LLM_PROVIDER] == "test_prov"
        assert llm_span.attributes[SpanAttributes.LLM_MODEL] == "test_mod"

from unittest.mock import patch
