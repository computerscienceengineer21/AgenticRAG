"""
Context construction span helpers.

Captures the context-building step that sits between reranking and
generation — selecting which chunks go into the prompt, how many
tokens they consume, and which ones were discarded.

Usage::

    from packages.observability.tracing.context_builder_spans import (
        trace_context_construction,
    )

    with manager.span("context.build") as sb:
        selected, discarded = trace_context_construction(
            sb=sb,
            chunks=reranked_chunks,
            scores=rerank_scores,
            max_tokens=3000,
            model="gpt-4o-mini",
        )
"""

from __future__ import annotations

import json
from typing import Any

from packages.observability.attributes import SpanAttributes
from packages.observability.tracing.span_builder import SpanBuilder


def trace_context_construction(
    sb: SpanBuilder,
    chunks: list[dict[str, Any]],
    scores: list[float],
    max_tokens: int,
    model: str | None = None,
    token_counts: list[int] | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """
    Record context construction details onto an existing span.

    Selects chunks greedily until ``max_tokens`` is reached,
    marks the rest as discarded, and attaches full attribution
    to the span.

    Args:
        sb:           SpanBuilder for the current span.
        chunks:       Reranked chunks (list of dicts with 'id', 'content', etc.).
        scores:       Rerank scores aligned with chunks.
        max_tokens:   Token budget for the context window.
        model:        Model name (for cost tracking context).
        token_counts: Pre-computed per-chunk token counts (optional).
                      Falls back to len(content.split()) * 1.3 heuristic.

    Returns:
        Tuple of (selected_chunks, discarded_chunks).
    """
    selected: list[dict[str, Any]] = []
    discarded: list[dict[str, Any]] = []
    running_tokens = 0

    for i, chunk in enumerate(chunks):
        score = scores[i] if i < len(scores) else 0.0
        content = str(chunk.get("content", ""))

        # Estimate tokens: use provided count or heuristic
        if token_counts and i < len(token_counts):
            chunk_tokens = token_counts[i]
        else:
            chunk_tokens = max(1, int(len(content.split()) * 1.3))

        chunk_with_meta = {
            **chunk,
            "_score": round(score, 4),
            "_tokens": chunk_tokens,
            "_rank": i,
        }

        if running_tokens + chunk_tokens <= max_tokens:
            selected.append(chunk_with_meta)
            running_tokens += chunk_tokens
        else:
            discarded.append(chunk_with_meta)

    # Attach selected chunks
    selected_summary = [
        {
            "rank": i,
            "id": c.get("id", ""),
            "source": c.get("source", ""),
            "score": c.get("_score", 0.0),
            "tokens": c.get("_tokens", 0),
            "preview": str(c.get("content", ""))[:150],
        }
        for i, c in enumerate(selected)
    ]

    # Attach discarded chunks
    discarded_summary = [
        {
            "rank": c.get("_rank", 0),
            "id": c.get("id", ""),
            "source": c.get("source", ""),
            "score": c.get("_score", 0.0),
            "tokens": c.get("_tokens", 0),
            "reason": "token_budget_exceeded",
        }
        for c in discarded
    ]

    sb.set(SpanAttributes.CONTEXT_SELECTED_COUNT, len(selected))
    sb.set(SpanAttributes.CONTEXT_DISCARDED_COUNT, len(discarded))
    sb.set(SpanAttributes.CONTEXT_TOTAL_TOKENS, running_tokens)
    sb.set(SpanAttributes.CONTEXT_MAX_TOKENS, max_tokens)
    sb.set(SpanAttributes.CONTEXT_TRUNCATED, len(discarded) > 0)

    if model:
        sb.set(SpanAttributes.LLM_MODEL, model)

    if selected_summary:
        sb.set_json(SpanAttributes.CONTEXT_SELECTED_CHUNKS, selected_summary)

    if discarded_summary:
        sb.set_json(SpanAttributes.CONTEXT_DISCARDED_CHUNKS, discarded_summary)

    # Add span events for significant truncation
    if len(discarded) > 0:
        sb.add_event(
            "context.truncation",
            {
                "discarded_count": len(discarded),
                "token_budget": max_tokens,
                "tokens_used": running_tokens,
            },
        )

    return selected, discarded


def trace_reranker_delta(
    sb: SpanBuilder,
    pre_rerank_chunks: list[dict[str, Any]],
    pre_rerank_scores: list[float],
    post_rerank_chunks: list[dict[str, Any]],
    post_rerank_scores: list[float],
) -> None:
    """
    Record ranking delta between retrieval and reranking.

    Captures which chunks moved up/down and by how much.

    Args:
        sb:                 SpanBuilder for the reranker span.
        pre_rerank_chunks:  Chunks before reranking (in retrieval order).
        pre_rerank_scores:  Retrieval scores.
        post_rerank_chunks: Chunks after reranking.
        post_rerank_scores: Reranker scores.
    """
    # Build id→rank map for pre-rerank order
    pre_rank_map: dict[str, int] = {
        str(c.get("id", i)): i
        for i, c in enumerate(pre_rerank_chunks)
    }

    delta_records = []
    for new_rank, (chunk, score) in enumerate(
        zip(post_rerank_chunks, post_rerank_scores)
    ):
        chunk_id = str(chunk.get("id", ""))
        old_rank = pre_rank_map.get(chunk_id, -1)
        old_score = (
            pre_rerank_scores[old_rank]
            if old_rank >= 0 and old_rank < len(pre_rerank_scores)
            else 0.0
        )

        delta_records.append({
            "id": chunk_id,
            "old_rank": old_rank,
            "new_rank": new_rank,
            "rank_delta": old_rank - new_rank,  # positive = moved up
            "old_score": round(float(old_score), 4),
            "new_score": round(float(score), 4),
            "score_delta": round(float(score) - float(old_score), 4),
        })

    sb.set_json(SpanAttributes.RERANKER_RANK_DELTAS, delta_records)
    sb.set(SpanAttributes.RERANKER_INPUT_COUNT, len(pre_rerank_chunks))
    sb.set(SpanAttributes.RERANKER_OUTPUT_COUNT, len(post_rerank_chunks))
