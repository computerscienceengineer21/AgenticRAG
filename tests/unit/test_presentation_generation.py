"""Tests for the generation strategy that attaches presentation blocks.

The prose answer must be identical to what structured generation would produce; the
blocks are additive, and unverifiable ones must not survive.
"""

from __future__ import annotations

import json

import pytest

from packages.core.context import ExecutionContext
from packages.generation.strategies.presentation import PresentationGeneration
from packages.shared.types import Chunk

EVIDENCE = "Fee revenue was 1,077.68 crore in FY25, up from 902.10 crore in FY24."


def _chunk(chunk_id: str = "c1", content: str = EVIDENCE, **metadata) -> Chunk:
    return Chunk(
        id=chunk_id,
        content=content,
        document_id="doc-1",
        chunk_index=0,
        metadata=metadata,
    )


@pytest.fixture
def strategy(monkeypatch):
    """A strategy whose only stubbed part is the LLM call itself."""
    instance = PresentationGeneration(config={"model": "stub", "temperature": 0.0})

    def _respond(payload: dict) -> None:
        async def _chat(prompt, system_prompt=None, chunks=None, **kwargs):
            return json.dumps(payload)

        monkeypatch.setattr(instance, "_ollama_chat", _chat)

    instance.respond_with = _respond
    return instance


def _input(chunks=None, **extra):
    return {
        "query": "how did fee revenue move?",
        "context": chunks if chunks is not None else [_chunk()],
        **extra,
    }


@pytest.mark.asyncio
async def test_a_verified_block_reaches_the_answer(strategy):
    strategy.respond_with(
        {
            "answer": "Fee revenue rose year on year.",
            "confidence": "high",
            "missing_information": False,
            "source_chunks": ["c1"],
            "presentation_blocks": [
                {"kind": "kpi", "label": "FY25 fee revenue", "value": "1,077.68 crore"}
            ],
        }
    )

    result = await strategy.execute(_input(), ExecutionContext())

    presentation = result.metadata["presentation"]
    assert [block["kind"] for block in presentation["blocks"]] == ["kpi"]
    assert result.text.startswith("Fee revenue rose")


@pytest.mark.asyncio
async def test_a_block_with_an_invented_figure_is_dropped(strategy):
    """A chart states a number more confidently than a sentence does."""
    strategy.respond_with(
        {
            "answer": "Fee revenue rose.",
            "confidence": "high",
            "missing_information": False,
            "source_chunks": ["c1"],
            "presentation_blocks": [
                {"kind": "kpi", "label": "FY25", "value": "5,555.55 crore"}
            ],
        }
    )

    result = await strategy.execute(_input(), ExecutionContext())

    assert "presentation" not in result.metadata
    assert result.metadata["presentation_dropped"]
    assert "5555.55" in result.metadata["presentation_dropped"][0]["reason"]


@pytest.mark.asyncio
async def test_the_answer_survives_when_every_block_is_dropped(strategy):
    """Falling back to prose must leave a complete, ordinary answer."""
    strategy.respond_with(
        {
            "answer": "Fee revenue rose year on year.",
            "confidence": "high",
            "missing_information": False,
            "source_chunks": ["c1"],
            "presentation_blocks": [{"kind": "kpi", "label": "x", "value": "9,999.99"}],
        }
    )

    result = await strategy.execute(_input(), ExecutionContext())

    assert result.text == "Fee revenue rose year on year."
    assert result.citations == ["c1"]
    assert result.metadata["confidence"] == "high"


@pytest.mark.asyncio
async def test_no_blocks_means_no_presentation_key(strategy):
    strategy.respond_with(
        {
            "answer": "Fee revenue rose.",
            "confidence": "high",
            "missing_information": False,
            "source_chunks": ["c1"],
            "presentation_blocks": [],
        }
    )

    result = await strategy.execute(_input(), ExecutionContext())

    assert "presentation" not in result.metadata


@pytest.mark.asyncio
async def test_the_raw_unverified_blocks_do_not_leak_onto_the_result(strategy):
    """A caller must not find a second, unchecked copy of what was filtered."""
    strategy.respond_with(
        {
            "answer": "a",
            "confidence": "low",
            "missing_information": False,
            "source_chunks": [],
            "presentation_blocks": [{"kind": "kpi", "label": "x", "value": "8,888.88"}],
        }
    )

    result = await strategy.execute(_input(), ExecutionContext())

    assert "presentation_blocks" not in result.metadata


@pytest.mark.asyncio
async def test_a_computed_result_set_becomes_blocks_without_the_model(strategy):
    """These numbers came from the query engine, not from a context window."""
    strategy.respond_with(
        {
            "answer": "Branch BR2 charges the most.",
            "confidence": "high",
            "missing_information": False,
            "source_chunks": [],
            "presentation_blocks": [],
        }
    )
    computed = _chunk(
        "computed",
        "Computed from table: fees",
        content_type="table_query_result",
        table_caption="Fees by branch",
        table_result_columns=["branch", "fee"],
        table_result_rows=[["BR1", "250.0"], ["BR2", "300.0"]],
    )

    result = await strategy.execute(_input([computed]), ExecutionContext())

    kinds = [block["kind"] for block in result.metadata["presentation"]["blocks"]]
    assert kinds == ["table", "bar"]
    # Figures nowhere in the prose evidence, and kept anyway — because they are the
    # engine's own output rather than a transcription.
    assert result.metadata["presentation"]["blocks"][0]["rows"] == [
        ["BR1", "250.0"],
        ["BR2", "300.0"],
    ]


@pytest.mark.asyncio
async def test_a_result_chunk_without_structured_rows_is_ignored(strategy):
    """Older runs carry only the rendered markdown; rebuilding from it would guess."""
    strategy.respond_with(
        {
            "answer": "a",
            "confidence": "high",
            "missing_information": False,
            "source_chunks": [],
            "presentation_blocks": [],
        }
    )
    legacy = _chunk("legacy", "Computed from table", content_type="table_query_result")

    result = await strategy.execute(_input([legacy]), ExecutionContext())

    assert "presentation" not in result.metadata


@pytest.mark.asyncio
async def test_the_layout_from_the_plan_is_carried_through(strategy):
    strategy.respond_with(
        {
            "answer": "a",
            "confidence": "high",
            "missing_information": False,
            "source_chunks": ["c1"],
            "presentation_blocks": [
                {"kind": "callout", "title": "Scope", "text": "Fee income only."}
            ],
        }
    )

    result = await strategy.execute(
        _input(presentation_layout="comparison"), ExecutionContext()
    )

    assert result.metadata["presentation"]["layout"] == "comparison"


@pytest.mark.asyncio
async def test_the_prompt_forbids_calculating_a_figure(strategy):
    """Verification enforces this, but a block never proposed is a better outcome."""
    system_prompt = strategy._build_system_prompt(
        allow_markdown_links=False, response_style="concise"
    )

    assert "presentation_blocks" in system_prompt
    assert "Never calculate" in system_prompt


@pytest.mark.asyncio
async def test_a_response_without_the_blocks_key_still_answers(strategy):
    """The model omitting the field must not be treated as a failure."""
    strategy.respond_with(
        {
            "answer": "Fee revenue rose.",
            "confidence": "high",
            "missing_information": False,
            "source_chunks": ["c1"],
        }
    )

    result = await strategy.execute(_input(), ExecutionContext())

    assert result.text == "Fee revenue rose."
    assert "presentation" not in result.metadata
