"""
Observability decorators — the primary integration surface for business code.

Decorators automatically:
  - Create spans with correct names and kinds
  - Attach input/output metadata
  - Propagate trace context across async calls
  - Handle exceptions (record + re-raise)
  - Emit latency metrics
  - Apply privacy redaction

Usage::

    @trace_agent(name="QueryTransformAgent")
    async def transform(self, input_data, context):
        ...

    @trace_tool
    async def run(self, state, config):
        ...

    @trace_llm(provider="openai", model="gpt-4o-mini")
    async def complete(self, prompt, ...):
        ...

    @trace_retrieval(retrieval_type="hybrid")
    async def retrieve(self, query, ...):
        ...

Design:
  - Decorators are lazy: they look up the ObservabilityManager at call time,
    not at decoration time. This allows decorating before setup_observability().
  - If the manager is not initialised, the decorated function runs untraced.
  - All decorators are async-compatible.
"""

from __future__ import annotations

import functools
import time
from collections.abc import Callable
from numbers import Real
from typing import Any, TypeVar

import structlog

from packages.observability.attributes import SpanAttributes

logger = structlog.get_logger(__name__)

F = TypeVar("F", bound=Callable[..., Any])


def _estimate_llm_cost(provider: str, model: str, input_tokens: int, output_tokens: int) -> float:
    """
    Estimate LLM API cost based on provider, model, and token usage.
    
    Uses approximate pricing (as of 2024-2025). These are rough estimates
    and should be updated as pricing changes.
    
    Args:
        provider: LLM provider name (openai, anthropic, etc.)
        model: Model identifier
        input_tokens: Number of input tokens
        output_tokens: Number of output tokens
        
    Returns:
        Estimated cost in USD
    """
    # Common model pricing per 1M tokens (input, output)
    # Source: provider documentation, subject to change
    PRICING: dict[str, dict[str, tuple[float, float]]] = {
        "openai": {
            "gpt-4o-mini": (0.15, 0.60),      # $0.15/M input, $0.60/M output
            "gpt-4o": (5.00, 15.00),
            "gpt-3.5-turbo": (0.50, 1.50),
        },
        "anthropic": {
            "claude-3-5-sonnet": (3.00, 15.00),
            "claude-3-opus": (15.00, 75.00),
        },
        "google": {
            "gemini-1.5-flash": (0.35, 1.05),
            "gemini-1.5-pro": (3.50, 10.50),
        },
    }
    
    try:
        provider_pricing = PRICING.get(provider.lower(), {})
        model_key = model.lower().split("/")[-1]  # Extract model name from path
        input_price, output_price = provider_pricing.get(model_key, (0.0, 0.0))
        
        # Calculate cost in USD
        cost = (input_tokens * input_price + output_tokens * output_price) / 1_000_000
        return round(cost, 6)
    except Exception:
        return 0.0


def _coerce_token_count(value: Any) -> int:
    """Return a safe integer token count for real numeric values only."""
    if isinstance(value, bool):
        return int(value)
    if isinstance(value, Real):
        return max(0, int(value))
    if isinstance(value, str):
        try:
            return max(0, int(value.strip()))
        except ValueError:
            return 0
    return 0


def _get_manager():
    """Lazy import to avoid circular deps and allow pre-setup decoration."""
    try:
        from packages.observability.manager import get_observability_manager
        return get_observability_manager()
    except RuntimeError:
        return None


# ---------------------------------------------------------------------------
# @trace_agent
# ---------------------------------------------------------------------------


def trace_agent(
    name: str | None = None,
    capture_input: bool = True,
    capture_output: bool = True,
) -> Callable[[F], F]:
    """
    Decorator for agent execute methods.

    Wraps the decorated async method with an agent-level span.
    Captures agent name, execution ID, input type, and success/failure.

    Args:
        name:           Override span name (defaults to class name).
        capture_input:  Whether to capture input type in span.
        capture_output: Whether to capture output success in span.

    Example::

        @trace_agent(name="QueryTransformAgent")
        async def _execute_internal(self, input_data, context, tool):
            ...
    """
    def decorator(func: F) -> F:
        @functools.wraps(func)
        async def wrapper(*args: Any, **kwargs: Any) -> Any:
            manager = _get_manager()
            if manager is None:
                return await func(*args, **kwargs)

            # Extract agent name from class or override
            agent_name = name
            if agent_name is None and args:
                agent_name = getattr(args[0], "name", type(args[0]).__name__)

            # Extract execution context if present
            execution_id = None
            for arg in args:
                if hasattr(arg, "execution_id"):
                    execution_id = str(arg.execution_id)
                    break

            agent_id = ""
            if args:
                agent_id = str(getattr(args[0], "agent_id", ""))

            t0 = time.perf_counter()
            with manager.trace_agent_execution(
                agent_name=agent_name or "unknown_agent",
                agent_id=agent_id,
                execution_id=execution_id,
            ) as sb:
                if capture_input and len(args) > 1:
                    sb.set(SpanAttributes.AGENT_INPUT_TYPE, type(args[1]).__name__)

                try:
                    result = await func(*args, **kwargs)
                    latency_ms = (time.perf_counter() - t0) * 1000
                    sb.set(SpanAttributes.AGENT_LATENCY_MS, round(latency_ms, 2))

                    if capture_output and result is not None:
                        success = getattr(result, "success", True)
                        sb.set(SpanAttributes.AGENT_SUCCESS, success)
                        if not success:
                            error = getattr(result, "error", "")
                            if error:
                                sb.set(SpanAttributes.AGENT_ERROR, str(error))

                    return result

                except Exception as exc:
                    latency_ms = (time.perf_counter() - t0) * 1000
                    sb.set(SpanAttributes.AGENT_LATENCY_MS, round(latency_ms, 2))
                    sb.set(SpanAttributes.AGENT_SUCCESS, False)
                    sb.set(SpanAttributes.AGENT_ERROR, str(exc))
                    raise

        return wrapper  # type: ignore[return-value]
    return decorator


# ---------------------------------------------------------------------------
# @trace_tool
# ---------------------------------------------------------------------------


def trace_tool[F: Callable[..., Any]](func: F) -> F:
    """
    Decorator for BaseTool.run() / execute() methods.

    Wraps the decorated async method with a tool-level span.
    Captures tool name, latency, tokens used, and success/failure.

    Example::

        @trace_tool
        async def run(self, state, config):
            ...
    """
    @functools.wraps(func)
    async def wrapper(*args: Any, **kwargs: Any) -> Any:
        manager = _get_manager()
        if manager is None:
            return await func(*args, **kwargs)

        # args[0] is self (BaseTool instance)
        tool_name = getattr(args[0], "name", type(args[0]).__name__)

        # Extract request_id from state (args[1])
        request_id = None
        if len(args) > 1:
            request_id = str(getattr(args[1], "request_id", ""))

        t0 = time.perf_counter()
        with manager.trace_tool_execution(
            tool_name=tool_name,
            request_id=request_id,
        ) as sb:
            try:
                result = await func(*args, **kwargs)
                latency_ms = (time.perf_counter() - t0) * 1000
                sb.set(SpanAttributes.TOOL_LATENCY_MS, round(latency_ms, 2))

                if result is not None:
                    sb.set(SpanAttributes.TOOL_SUCCESS, getattr(result, "success", True))
                    tokens = _coerce_token_count(getattr(result, "tokens_used", 0))
                    if tokens:
                        sb.set(SpanAttributes.TOOL_TOKENS_USED, tokens)
                    error = getattr(result, "error", None)
                    if error:
                        sb.set(SpanAttributes.TOOL_ERROR, str(error))

                return result

            except Exception as exc:
                latency_ms = (time.perf_counter() - t0) * 1000
                sb.set(SpanAttributes.TOOL_LATENCY_MS, round(latency_ms, 2))
                sb.set(SpanAttributes.TOOL_SUCCESS, False)
                sb.set(SpanAttributes.TOOL_ERROR, str(exc))
                raise

    return wrapper  # type: ignore[return-value]


# ---------------------------------------------------------------------------
# @trace_llm
# ---------------------------------------------------------------------------


def trace_llm(
    provider: str | None = None,
    model: str | None = None,
    capture_prompt: bool = True,
    capture_response: bool = True,
) -> Callable[[F], F]:
    """
    Decorator for LLM client complete() methods.

    Captures provider, model, token usage, latency, and optionally
    the prompt and response (subject to privacy policy).

    Args:
        provider:         LLM provider name override.
        model:            Model name override.
        capture_prompt:   Whether to capture the prompt text.
        capture_response: Whether to capture the response text.

    Example::

        @trace_llm(provider="openai")
        async def complete(self, prompt, system_prompt=None, **kwargs):
            ...
    """
    def decorator(func: F) -> F:
        @functools.wraps(func)
        async def wrapper(*args: Any, **kwargs: Any) -> Any:
            manager = _get_manager()
            if manager is None:
                return await func(*args, **kwargs)

            # Resolve provider/model from instance config or override
            _provider = provider
            _model = model
            if args and hasattr(args[0], "config"):
                cfg = args[0].config
                _provider = _provider or getattr(cfg, "provider", "unknown")
                _model = _model or getattr(cfg, "model", "unknown")

            t0 = time.perf_counter()
            with manager.trace_llm_call(
                provider=_provider or "unknown",
                model=_model or "unknown",
            ) as sb:
                # Capture prompt (subject to privacy policy)
                if capture_prompt and manager.config.tracing.capture_prompts:
                    prompt_text = args[1] if len(args) > 1 else kwargs.get("prompt", "")
                    system_text = kwargs.get("system_prompt", "")
                    if prompt_text:
                        sb.set(SpanAttributes.LLM_PROMPT_USER, str(prompt_text))
                    if system_text:
                        sb.set(SpanAttributes.LLM_PROMPT_SYSTEM, str(system_text))

                try:
                    result = await func(*args, **kwargs)
                    latency_ms = (time.perf_counter() - t0) * 1000
                    sb.set(SpanAttributes.LLM_LATENCY_MS, round(latency_ms, 2))

                    if result is not None:
                        tokens = _coerce_token_count(getattr(result, "tokens_used", 0))
                        if tokens:
                            sb.set(SpanAttributes.LLM_TOKENS_TOTAL, tokens)
                        finish_reason = getattr(result, "finish_reason", "")
                        if finish_reason:
                            sb.set(SpanAttributes.LLM_FINISH_REASON, finish_reason)
                        
                        # Cost tracking
                        input_tokens = _coerce_token_count(getattr(result, "input_tokens", 0))
                        if input_tokens == 0:
                            input_tokens = _coerce_token_count(getattr(result, "tokens_input", 0))
                        output_tokens = _coerce_token_count(getattr(result, "output_tokens", 0))
                        if output_tokens == 0:
                            output_tokens = _coerce_token_count(getattr(result, "tokens_output", 0))
                        if input_tokens:
                            sb.set(SpanAttributes.LLM_TOKENS_INPUT, input_tokens)
                        if output_tokens:
                            sb.set(SpanAttributes.LLM_TOKENS_OUTPUT, output_tokens)
                        
                        # Calculate cost if model and provider are known
                        cost = _estimate_llm_cost(_provider or "unknown", _model or "unknown", input_tokens, output_tokens)
                        if cost > 0:
                            sb.set(SpanAttributes.LLM_COST, round(cost, 6))
                        
                        if capture_response and manager.config.tracing.capture_outputs:
                            content = getattr(result, "content", "")
                            if content:
                                sb.set(SpanAttributes.LLM_RESPONSE_TEXT, str(content))

                    return result

                except Exception as exc:
                    latency_ms = (time.perf_counter() - t0) * 1000
                    sb.set(SpanAttributes.LLM_LATENCY_MS, round(latency_ms, 2))
                    sb.set(SpanAttributes.LLM_ERROR, str(exc))
                    raise

        return wrapper  # type: ignore[return-value]
    return decorator


# ---------------------------------------------------------------------------
# @trace_retrieval
# ---------------------------------------------------------------------------


def trace_retrieval(
    retrieval_type: str = "unknown",
    capture_chunks: bool = True,
) -> Callable[[F], F]:
    """
    Decorator for retrieval agent execute methods.

    Captures retrieval type, top_k, latency, number of results,
    and optionally the retrieved chunks.

    Args:
        retrieval_type: dense | sparse | hybrid | graph | parent_child
        capture_chunks: Whether to capture chunk metadata.

    Example::

        @trace_retrieval(retrieval_type="hybrid")
        async def retrieve(self, query, strategy="hybrid", top_k=10, ...):
            ...
    """
    def decorator(func: F) -> F:
        @functools.wraps(func)
        async def wrapper(*args: Any, **kwargs: Any) -> Any:
            manager = _get_manager()
            if manager is None:
                return await func(*args, **kwargs)

            top_k = kwargs.get("top_k", None)
            t0 = time.perf_counter()

            with manager.trace_retrieval(
                retrieval_type=retrieval_type,
                top_k=top_k,
            ) as sb:
                try:
                    result = await func(*args, **kwargs)
                    latency_ms = (time.perf_counter() - t0) * 1000
                    sb.set(SpanAttributes.RETRIEVAL_LATENCY_MS, round(latency_ms, 2))

                    if result is not None and capture_chunks:
                        chunks = getattr(result, "chunks", [])
                        scores = getattr(result, "scores", [])
                        sb.set(SpanAttributes.RETRIEVAL_NUM_RESULTS, len(chunks))
                        if scores:
                            sb.set_json(SpanAttributes.RETRIEVAL_SCORES, scores[:20])
                        if chunks and manager.config.tracing.capture_retrieved_chunks:
                            manager.log_retrieved_chunks(sb, [
                                {
                                    "id": getattr(c, "id", ""),
                                    "score": scores[i] if i < len(scores) else 0.0,
                                    "source": getattr(c, "source", ""),
                                    "content": getattr(c, "content", ""),
                                }
                                for i, c in enumerate(chunks[:20])
                            ])

                    return result

                except Exception as exc:
                    latency_ms = (time.perf_counter() - t0) * 1000
                    sb.set(SpanAttributes.RETRIEVAL_LATENCY_MS, round(latency_ms, 2))
                    sb.set(SpanAttributes.RETRIEVAL_ERROR, str(exc))
                    raise

        return wrapper  # type: ignore[return-value]
    return decorator


# ---------------------------------------------------------------------------
# @trace_reranker
# ---------------------------------------------------------------------------


def trace_reranker(
    reranker_type: str = "unknown",
) -> Callable[[F], F]:
    """
    Decorator for reranker execute methods.

    Captures reranker type, input/output counts, scores, and latency.

    Args:
        reranker_type: cross_encoder | llm | colbert | flashrank

    Example::

        @trace_reranker(reranker_type="cross_encoder")
        async def rerank(self, retrieval_result, ...):
            ...
    """
    def decorator(func: F) -> F:
        @functools.wraps(func)
        async def wrapper(*args: Any, **kwargs: Any) -> Any:
            manager = _get_manager()
            if manager is None:
                return await func(*args, **kwargs)

            t0 = time.perf_counter()
            with manager.trace_reranker(reranker_type=reranker_type) as sb:
                # Capture input count
                if len(args) > 1:
                    input_result = args[1]
                    input_chunks = getattr(input_result, "chunks", [])
                    sb.set(SpanAttributes.RERANKER_INPUT_COUNT, len(input_chunks))

                try:
                    result = await func(*args, **kwargs)
                    latency_ms = (time.perf_counter() - t0) * 1000
                    sb.set(SpanAttributes.RERANKER_LATENCY_MS, round(latency_ms, 2))

                    if result is not None:
                        output_chunks = getattr(result, "chunks", [])
                        output_scores = getattr(result, "scores", [])
                        sb.set(SpanAttributes.RERANKER_OUTPUT_COUNT, len(output_chunks))
                        if output_scores:
                            sb.set_json(SpanAttributes.RERANKER_SCORES, output_scores[:20])
                        
                        # Log reranker delta to show ranking changes
                        try:
                            if len(args) > 1:
                                input_result = args[1]
                                pre_chunks = getattr(input_result, "chunks", [])
                                pre_scores = getattr(input_result, "scores", [])
                                manager.log_reranker_delta(
                                    sb=sb,
                                    pre_rerank_chunks=pre_chunks,
                                    pre_rerank_scores=pre_scores,
                                    post_rerank_chunks=output_chunks,
                                    post_rerank_scores=output_scores,
                                )
                        except Exception:
                            pass

                    return result

                except Exception as exc:
                    latency_ms = (time.perf_counter() - t0) * 1000
                    sb.set(SpanAttributes.RERANKER_LATENCY_MS, round(latency_ms, 2))
                    sb.set(SpanAttributes.RERANKER_ERROR, str(exc))
                    raise

        return wrapper  # type: ignore[return-value]
    return decorator


# ---------------------------------------------------------------------------
# @trace_pipeline
# ---------------------------------------------------------------------------


def trace_pipeline(
    name: str | None = None,
) -> Callable[[F], F]:
    """
    Decorator for orchestrator / pipeline methods.

    Creates a root SERVER span for the full pipeline execution.

    Args:
        name: Pipeline name override.

    Example::

        @trace_pipeline(name="query_pipeline")
        async def execute_query(self, query, context=None):
            ...
    """
    def decorator(func: F) -> F:
        @functools.wraps(func)
        async def wrapper(*args: Any, **kwargs: Any) -> Any:
            manager = _get_manager()
            if manager is None:
                return await func(*args, **kwargs)

            pipeline_name = name or func.__name__

            # Extract execution_id from context arg
            execution_id = None
            for arg in list(args) + list(kwargs.values()):
                if hasattr(arg, "execution_id"):
                    execution_id = str(arg.execution_id)
                    break

            t0 = time.perf_counter()
            with manager.trace_pipeline(
                pipeline_name=pipeline_name,
                execution_id=execution_id,
            ) as sb:
                try:
                    result = await func(*args, **kwargs)
                    latency_ms = (time.perf_counter() - t0) * 1000
                    sb.set(SpanAttributes.PIPELINE_LATENCY_MS, round(latency_ms, 2))
                    sb.set(SpanAttributes.PIPELINE_SUCCESS, True)
                    return result

                except Exception as exc:
                    latency_ms = (time.perf_counter() - t0) * 1000
                    sb.set(SpanAttributes.PIPELINE_LATENCY_MS, round(latency_ms, 2))
                    sb.set(SpanAttributes.PIPELINE_SUCCESS, False)
                    sb.set(SpanAttributes.PIPELINE_ERROR, str(exc))
                    raise
        return wrapper  # type: ignore[return-value]
    return decorator


# ---------------------------------------------------------------------------
# @trace_generation
# ---------------------------------------------------------------------------


def trace_generation(
    strategy: str | None = None,
) -> Callable[[F], F]:
    """
    Decorator for generation agent methods.
    """
    def decorator(func: F) -> F:
        @functools.wraps(func)
        async def wrapper(*args: Any, **kwargs: Any) -> Any:
            manager = _get_manager()
            if manager is None:
                return await func(*args, **kwargs)

            _strategy = strategy or kwargs.get("strategy")

            t0 = time.perf_counter()
            with manager.trace_generation(strategy=_strategy) as sb:
                try:
                    result = await func(*args, **kwargs)
                    latency_ms = (time.perf_counter() - t0) * 1000
                    sb.set(SpanAttributes.GENERATION_LATENCY_MS, round(latency_ms, 2))
                    return result
                except Exception as exc:
                    latency_ms = (time.perf_counter() - t0) * 1000
                    sb.set(SpanAttributes.GENERATION_LATENCY_MS, round(latency_ms, 2))
                    sb.set(SpanAttributes.GENERATION_ERROR, str(exc))
                    raise
        return wrapper  # type: ignore[return-value]
    return decorator


# ---------------------------------------------------------------------------
# @trace_ingestion
# ---------------------------------------------------------------------------


def trace_ingestion(
    parser_strategy: str | None = None,
    chunking_strategy: str | None = None,
    embedding_strategy: str | None = None,
) -> Callable[[F], F]:
    """
    Decorator for ingestion pipeline methods.
    """
    def decorator(func: F) -> F:
        @functools.wraps(func)
        async def wrapper(*args: Any, **kwargs: Any) -> Any:
            manager = _get_manager()
            if manager is None:
                return await func(*args, **kwargs)

            # Try to extract document count from input
            doc_count = 0
            if args and hasattr(args[0], "documents"):
                doc_count = len(getattr(args[0], "documents", []))
            elif "documents" in kwargs:
                doc_count = len(kwargs["documents"])

            with manager.trace_ingestion(
                document_count=doc_count,
                parser_strategy=parser_strategy,
                chunking_strategy=chunking_strategy,
                embedding_strategy=embedding_strategy,
            ) as sb:
                try:
                    result = await func(*args, **kwargs)
                    sb.set(SpanAttributes.INGESTION_SUCCESS, True)
                    return result
                except Exception as exc:
                    sb.set(SpanAttributes.INGESTION_SUCCESS, False)
                    sb.set(SpanAttributes.INGESTION_ERROR, str(exc))
                    raise
        return wrapper  # type: ignore[return-value]
    return decorator


# ---------------------------------------------------------------------------
# @trace_evaluation
# ---------------------------------------------------------------------------


def trace_evaluation(
    eval_type: str | None = None,
) -> Callable[[F], F]:
    """
    Decorator for evaluation methods.
    """
    def decorator(func: F) -> F:
        @functools.wraps(func)
        async def wrapper(*args: Any, **kwargs: Any) -> Any:
            manager = _get_manager()
            if manager is None:
                return await func(*args, **kwargs)

            _eval_type = eval_type or getattr(args[0], "name", "unknown")

            with manager.trace_evaluation(eval_type=_eval_type) as sb:
                try:
                    result = await func(*args, **kwargs)
                    if result is not None:
                        sb.set(SpanAttributes.EVAL_SCORE, getattr(result, "score", 0.0))
                    return result
                except Exception as exc:
                    sb.set(SpanAttributes.EVAL_ERROR, str(exc))
                    raise
        return wrapper  # type: ignore[return-value]
    return decorator
