"""
Unit tests for observability decorators.
"""

from unittest.mock import MagicMock, patch
import pytest
import asyncio
from packages.observability.decorators import (
    trace_agent, trace_tool, trace_llm, trace_retrieval, 
    trace_reranker, trace_pipeline, trace_generation, 
    trace_ingestion, trace_evaluation
)
from packages.observability.attributes import SpanAttributes


@pytest.fixture
def mock_manager():
    manager = MagicMock()
    # Mock context managers for all tracing methods
    manager.trace_agent_execution.return_value.__enter__.return_value = MagicMock()
    manager.trace_tool_execution.return_value.__enter__.return_value = MagicMock()
    manager.trace_llm_call.return_value.__enter__.return_value = MagicMock()
    manager.trace_retrieval.return_value.__enter__.return_value = MagicMock()
    manager.trace_reranker.return_value.__enter__.return_value = MagicMock()
    manager.trace_pipeline.return_value.__enter__.return_value = MagicMock()
    manager.trace_generation.return_value.__enter__.return_value = MagicMock()
    manager.trace_ingestion.return_value.__enter__.return_value = MagicMock()
    manager.trace_evaluation.return_value.__enter__.return_value = MagicMock()
    
    # Mock config
    manager.config.tracing.capture_prompts = True
    manager.config.tracing.capture_outputs = True
    manager.config.tracing.capture_retrieved_chunks = True
    
    return manager


@pytest.mark.asyncio
async def test_trace_agent_decorator(mock_manager):
    with patch("packages.observability.decorators._get_manager", return_value=mock_manager):
        class MockAgent:
            name = "TestAgent"
            agent_id = "agent-123"
            
            @trace_agent()
            async def execute(self, input_data):
                return MagicMock(success=True)

        agent = MockAgent()
        await agent.execute("input")
        
        mock_manager.trace_agent_execution.assert_called_once_with(
            agent_name="TestAgent",
            agent_id="agent-123",
            execution_id=None
        )
        sb = mock_manager.trace_agent_execution.return_value.__enter__.return_value
        sb.set.assert_any_call(SpanAttributes.AGENT_INPUT_TYPE, "str")
        sb.set.assert_any_call(SpanAttributes.AGENT_SUCCESS, True)


@pytest.mark.asyncio
async def test_trace_tool_decorator(mock_manager):
    with patch("packages.observability.decorators._get_manager", return_value=mock_manager):
        class MockTool:
            name = "TestTool"
            
            @trace_tool
            async def run(self, state):
                return MagicMock(success=True, tokens_used=10)

        tool = MockTool()
        state = MagicMock(request_id="req-456")
        await tool.run(state)
        
        mock_manager.trace_tool_execution.assert_called_once_with(
            tool_name="TestTool",
            request_id="req-456"
        )
        sb = mock_manager.trace_tool_execution.return_value.__enter__.return_value
        sb.set.assert_any_call(SpanAttributes.TOOL_SUCCESS, True)
        sb.set.assert_any_call(SpanAttributes.TOOL_TOKENS_USED, 10)


@pytest.mark.asyncio
async def test_trace_llm_decorator(mock_manager):
    with patch("packages.observability.decorators._get_manager", return_value=mock_manager):
        class MockLLM:
            config = MagicMock(provider="openai", model="gpt-4")
            
            @trace_llm()
            async def complete(self, prompt, system_prompt=None):
                return MagicMock(content="response", tokens_used=50, finish_reason="stop")

        llm = MockLLM()
        await llm.complete("Hello", system_prompt="Be helpful")
        
        mock_manager.trace_llm_call.assert_called_once_with(
            provider="openai",
            model="gpt-4"
        )
        sb = mock_manager.trace_llm_call.return_value.__enter__.return_value
        sb.set.assert_any_call(SpanAttributes.LLM_PROMPT_USER, "Hello")
        sb.set.assert_any_call(SpanAttributes.LLM_PROMPT_SYSTEM, "Be helpful")
        sb.set.assert_any_call(SpanAttributes.LLM_RESPONSE_TEXT, "response")
        sb.set.assert_any_call(SpanAttributes.LLM_TOKENS_TOTAL, 50)


@pytest.mark.asyncio
async def test_trace_retrieval_decorator(mock_manager):
    with patch("packages.observability.decorators._get_manager", return_value=mock_manager):
        class MockRetrieval:
            @trace_retrieval(retrieval_type="dense")
            async def retrieve(self, query, top_k=5):
                chunk = MagicMock(id="c1", source="doc1", content="text")
                return MagicMock(chunks=[chunk], scores=[0.9])

        retrieval = MockRetrieval()
        await retrieval.retrieve("query", top_k=5)
        
        mock_manager.trace_retrieval.assert_called_once_with(
            retrieval_type="dense",
            top_k=5
        )
        sb = mock_manager.trace_retrieval.return_value.__enter__.return_value
        sb.set.assert_any_call(SpanAttributes.RETRIEVAL_NUM_RESULTS, 1)


@pytest.mark.asyncio
async def test_trace_reranker_decorator(mock_manager):
    with patch("packages.observability.decorators._get_manager", return_value=mock_manager):
        class MockReranker:
            @trace_reranker(reranker_type="cross_encoder")
            async def rerank(self, retrieval_result):
                return MagicMock(chunks=retrieval_result.chunks, scores=[0.95])

        reranker = MockReranker()
        retrieval_result = MagicMock(chunks=[MagicMock()])
        await reranker.rerank(retrieval_result)
        
        mock_manager.trace_reranker.assert_called_once_with(reranker_type="cross_encoder")
        sb = mock_manager.trace_reranker.return_value.__enter__.return_value
        sb.set.assert_any_call(SpanAttributes.RERANKER_INPUT_COUNT, 1)
        sb.set.assert_any_call(SpanAttributes.RERANKER_OUTPUT_COUNT, 1)


@pytest.mark.asyncio
async def test_trace_pipeline_decorator(mock_manager):
    with patch("packages.observability.decorators._get_manager", return_value=mock_manager):
        @trace_pipeline(name="test_pipe")
        async def my_pipeline(ctx):
            return "done"

        ctx = MagicMock(execution_id="exec-789")
        await my_pipeline(ctx)
        
        mock_manager.trace_pipeline.assert_called_once_with(
            pipeline_name="test_pipe",
            execution_id="exec-789"
        )


@pytest.mark.asyncio
async def test_decorator_error_handling(mock_manager):
    with patch("packages.observability.decorators._get_manager", return_value=mock_manager):
        @trace_pipeline()
        async def failing_pipeline():
            raise ValueError("oops")

        with pytest.raises(ValueError, match="oops"):
            await failing_pipeline()
            
        sb = mock_manager.trace_pipeline.return_value.__enter__.return_value
        sb.set.assert_any_call(SpanAttributes.PIPELINE_SUCCESS, False)
