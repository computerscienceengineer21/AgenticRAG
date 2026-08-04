"""Unit tests for generation strategies."""

import pytest

from packages.core.context import ExecutionContext
from packages.generation.strategies.generation import (
    _RESPONSE_STYLE_INSTRUCTIONS,
    CitationGeneration,
    StandardGeneration,
    StructuredGeneration,
)
from packages.shared.types import Chunk


_STRATEGY_CASES = [
    (StandardGeneration, "answer"),
    (
        StructuredGeneration,
        '{"answer":"answer","confidence":"high","missing_information":false,"source_chunks":[]}',
    ),
    (CitationGeneration, "answer"),
]


async def _capture_system_prompt(strategy_class, response_text, **kwargs) -> str:
    """Run _generate_with_llm against a stub chat and return the system prompt."""
    strategy = strategy_class(config={"model": "test-model"})
    seen: dict[str, object] = {}

    async def fake_chat(prompt, system_prompt=None, chunks=None):
        seen["system_prompt"] = system_prompt
        return response_text

    strategy._ollama_chat = fake_chat  # type: ignore[method-assign]

    await strategy._generate_with_llm("prompt", [], **kwargs)
    return str(seen["system_prompt"])


# These assert the *wiring* — that the selected style's instruction reaches the
# system prompt. The exact wording is pinned separately in
# test_prompt_integrity.py, so tuning a prompt does not falsely fail these.
@pytest.mark.asyncio
@pytest.mark.parametrize(("strategy_class", "response_text"), _STRATEGY_CASES)
@pytest.mark.parametrize("style", sorted(_RESPONSE_STYLE_INSTRUCTIONS))
async def test_generation_system_prompt_uses_selected_response_style(
    strategy_class,
    response_text,
    style,
):
    system_prompt = await _capture_system_prompt(
        strategy_class,
        response_text,
        response_style=style,
    )
    assert _RESPONSE_STYLE_INSTRUCTIONS[style] in system_prompt


@pytest.mark.asyncio
async def test_generation_system_prompt_defaults_to_concise_style():
    system_prompt = await _capture_system_prompt(StandardGeneration, "answer")
    assert _RESPONSE_STYLE_INSTRUCTIONS["concise"] in system_prompt


@pytest.mark.asyncio
async def test_unknown_response_style_falls_back_to_concise():
    """An unsupported style must degrade to concise, not leak into the prompt."""
    system_prompt = await _capture_system_prompt(
        StandardGeneration,
        "answer",
        response_style="rizzed-up-shakespeare",
    )
    assert _RESPONSE_STYLE_INSTRUCTIONS["concise"] in system_prompt
    assert "rizzed-up-shakespeare" not in system_prompt


@pytest.mark.asyncio
async def test_standard_generation_passes_chunks_to_llm():
    """Standard generation should pass normalized chunks into the LLM call."""
    strategy = StandardGeneration(config={"model": "test-model"})
    seen: dict[str, object] = {}

    async def fake_generate(prompt: str, chunks, **kwargs):
        seen["prompt"] = prompt
        seen["chunks"] = chunks
        return "grounded answer"

    strategy._generate_with_llm = fake_generate  # type: ignore[method-assign]

    result = await strategy.execute(
        {
            "query": "What is in the document?",
            "context": [
                {
                    "id": "chunk-1",
                    "content": "Document evidence.",
                    "document_id": "doc-1",
                    "chunk_index": 0,
                    "metadata": {"source": "doc.txt", "corpus_id": "corp-1"},
                }
            ],
        },
        ExecutionContext(),
    )

    assert result.text == "grounded answer"
    assert result.citations == ["chunk-1"]
    assert result.metadata["confidence"] == "medium"
    assert result.metadata["missing_information"] is False
    assert result.metadata["source_chunk_ids"] == ["chunk-1"]
    assert result.metadata["corpus_id"] == "corp-1"
    assert result.metadata["document_ids"] == ["doc-1"]
    assert "Document evidence." in seen["prompt"]
    assert seen["chunks"]
    assert len(seen["chunks"]) == 1
    assert seen["chunks"][0].id == "chunk-1"
    assert len(result.metadata["citations"]) == 1
    assert result.metadata["citations"][0]["chunk_id"] == "chunk-1"
    assert result.metadata["citations"][0]["excerpt"] == "Document evidence."


@pytest.mark.asyncio
async def test_standard_generation_citations_include_page_and_line_metadata():
    strategy = StandardGeneration(config={"model": "test-model"})

    async def fake_generate(prompt: str, chunks, **kwargs):
        return "grounded answer"

    strategy._generate_with_llm = fake_generate  # type: ignore[method-assign]

    result = await strategy.execute(
        {
            "query": "What is on page 2?",
            "context": [
                {
                    "id": "chunk-2",
                    "content": "Second page evidence.",
                    "document_id": "doc-1",
                    "chunk_index": 1,
                    "metadata": {
                        "filename": "sample.pdf",
                        "page_start": 2,
                        "page_end": 2,
                        "line_start": 5,
                        "line_end": 7,
                        "char_start": 100,
                        "char_end": 121,
                    },
                }
            ],
        },
        ExecutionContext(),
    )

    citation = result.metadata["citations"][0]
    assert citation["page_start"] == 2
    assert citation["line_start"] == 5
    assert citation["filename"] == "sample.pdf"


@pytest.mark.asyncio
async def test_standard_generation_citations_include_html_links():
    strategy = StandardGeneration(config={"model": "test-model"})

    async def fake_generate(prompt: str, chunks, **kwargs):
        return "The Sapphiro card includes lounge access."

    strategy._generate_with_llm = fake_generate  # type: ignore[method-assign]

    result = await strategy.execute(
        {
            "query": "What is the link to the Sapphiro card page?",
            "context": [
                {
                    "id": "chunk-html-1",
                    "content": "### Sapphiro\n\nLounge access.\n\n[View details](https://www.icici.bank.in/personal-banking/cards/credit-card/sapphiro-card)",
                    "document_id": "doc-html",
                    "chunk_index": 0,
                    "metadata": {
                        "filename": "icici cards.html",
                        "source_url": "https://www.icici.bank.in/personal-banking/cards/credit-card/sapphiro-card",
                        "links": [
                            {
                                "text": "View details",
                                "href": "https://www.icici.bank.in/personal-banking/cards/credit-card/sapphiro-card",
                            }
                        ],
                    },
                }
            ],
        },
        ExecutionContext(),
    )

    citation = result.metadata["citations"][0]
    assert citation["source_url"].endswith("/sapphiro-card")
    assert citation["links"][0]["text"] == "View details"


@pytest.mark.asyncio
async def test_standard_generation_omits_links_when_query_does_not_ask():
    strategy = StandardGeneration(config={"model": "test-model"})

    async def fake_generate(prompt: str, chunks, **kwargs):
        return "The Sapphiro card includes lounge access."

    strategy._generate_with_llm = fake_generate  # type: ignore[method-assign]

    result = await strategy.execute(
        {
            "query": "What benefits does Sapphiro offer?",
            "context": [
                {
                    "id": "chunk-html-1",
                    "content": "[View details](https://www.icici.bank.in/personal-banking/cards/credit-card/sapphiro-card)",
                    "document_id": "doc-html",
                    "chunk_index": 0,
                    "metadata": {
                        "source_url": "https://www.icici.bank.in/personal-banking/cards/credit-card/sapphiro-card",
                        "links": [
                            {
                                "text": "View details",
                                "href": "https://www.icici.bank.in/personal-banking/cards/credit-card/sapphiro-card",
                            }
                        ],
                    },
                }
            ],
        },
        ExecutionContext(),
    )

    citation = result.metadata["citations"][0]
    assert "source_url" not in citation
    assert "links" not in citation


@pytest.mark.asyncio
async def test_standard_generation_keeps_in_answer_links_and_strips_source_footers():
    strategy = StandardGeneration(config={"model": "test-model"})

    async def fake_generate(prompt: str, chunks, **kwargs):
        return (
            "Open [Sapphiro](https://www.icici.bank.in/personal-banking/cards/credit-card/sapphiro-card) "
            "for details.\n\n"
            "Sources:\n"
            "- https://www.icici.bank.in/personal-banking/cards/credit-card/sapphiro-card"
        )

    strategy._generate_with_llm = fake_generate  # type: ignore[method-assign]

    result = await strategy.execute(
        {
            "query": "What benefits does Sapphiro offer?",
            "context": [
                {
                    "id": "chunk-html-1",
                    "content": "Sapphiro card page",
                    "document_id": "doc-html",
                    "chunk_index": 0,
                    "metadata": {},
                }
            ],
        },
        ExecutionContext(),
    )

    assert "[Sapphiro](https://www.icici.bank.in/personal-banking/cards/credit-card/sapphiro-card)" in result.text
    assert "Sources:" not in result.text


@pytest.mark.asyncio
async def test_standard_generation_marks_missing_information_when_answer_says_context_is_insufficient():
    strategy = StandardGeneration(config={"model": "test-model"})

    async def fake_generate(prompt: str, chunks, **kwargs):
        return "The provided context does not contain information needed to answer this."

    strategy._generate_with_llm = fake_generate  # type: ignore[method-assign]

    result = await strategy.execute(
        {
            "query": "What is the answer?",
            "context": [
                {
                    "id": "chunk-1",
                    "content": "Weak evidence only.",
                    "document_id": "doc-1",
                    "chunk_index": 0,
                    "metadata": {"corpus_id": "corp-1"},
                }
            ],
        },
        ExecutionContext(),
    )

    assert result.metadata["confidence"] == "low"
    assert result.metadata["missing_information"] is True
    assert result.metadata["source_chunk_ids"] == ["chunk-1"]
    assert result.metadata["corpus_id"] == "corp-1"
    assert result.metadata["document_ids"] == ["doc-1"]


@pytest.mark.asyncio
async def test_standard_generation_uses_conversation_history_when_document_context_is_empty():
    strategy = StandardGeneration(config={"model": "test-model"})
    seen: dict[str, object] = {}

    async def fake_generate(prompt: str, chunks, **kwargs):
        seen["prompt"] = prompt
        seen["chunks"] = chunks
        return "You previously asked about profit after tax and currency clarification."

    strategy._generate_with_llm = fake_generate  # type: ignore[method-assign]

    result = await strategy.execute(
        {
            "query": "Give me summary of all queries asked by me in above chat.",
            "context": [],
            "conversation_history": [
                {"role": "user", "content": "What was ICICI's profit after tax in fiscal year 2024-25?"},
                {"role": "assistant", "content": "ICICI Bank's profit after tax for fiscal 2025 was 472.27 billion."},
                {"role": "user", "content": "Is this value in rupee or dollar?"},
            ],
        },
        ExecutionContext(),
    )

    assert "Conversation history:" in seen["prompt"]
    assert "profit after tax" in seen["prompt"]
    assert seen["chunks"] == []
    assert result.text == "You previously asked about profit after tax and currency clarification."
    assert result.metadata["missing_information"] is False
    assert result.metadata["source_chunk_ids"] == []
    assert result.metadata["conversation_grounded"] is True


@pytest.mark.asyncio
async def test_standard_generation_replaces_chunk_ids_with_document_names():
    """Chunk ids echoed by the LLM are shown as the source document name."""
    strategy = StandardGeneration(config={"model": "test-model"})

    async def fake_generate(prompt: str, chunks, **kwargs):
        return (
            "According to the document [09d84b57-8698-45cd-8dda-860a5332d477], "
            "profit after tax was 472.27 billion."
        )

    strategy._generate_with_llm = fake_generate  # type: ignore[method-assign]

    result = await strategy.execute(
        {
            "query": "What are the profits of ICICI in fy 25?",
            "context": [
                {
                    "id": "09d84b57-8698-45cd-8dda-860a5332d477",
                    "content": "Profit after tax 472.27 billion.",
                    "document_id": "doc-1",
                    "chunk_index": 0,
                    "metadata": {"filename": "annual-report-2024-25.pdf"},
                }
            ],
        },
        ExecutionContext(),
    )

    assert "09d84b57-8698-45cd-8dda-860a5332d477" not in result.text
    assert result.text == (
        "According to the document [annual-report-2024-25.pdf], "
        "profit after tax was 472.27 billion."
    )
    assert result.citations == ["09d84b57-8698-45cd-8dda-860a5332d477"]


@pytest.mark.asyncio
async def test_citation_generation_prefers_title_and_drops_unknown_ids():
    """Titles win over filenames, and ids absent from context are removed."""
    strategy = CitationGeneration(config={"model": "test-model"})

    async def fake_chat(prompt, system_prompt=None, chunks=None):
        return (
            "Profit after tax was 472.27 billion [chunk-2] "
            "and revenue grew [chunk-9]."
        )

    strategy._ollama_chat = fake_chat  # type: ignore[method-assign]

    result = await strategy.execute(
        {
            "query": "What are the profits of ICICI in fy 25?",
            "context": [
                {
                    "id": "chunk-2",
                    "content": "Profit after tax 472.27 billion.",
                    "document_id": "doc-1",
                    "chunk_index": 1,
                    "metadata": {
                        "title": "Annual Report 2024-25",
                        "filename": "annual-report.pdf",
                    },
                }
            ],
        },
        ExecutionContext(),
    )

    assert result.text == (
        "Profit after tax was 472.27 billion [Annual Report 2024-25] "
        "and revenue grew."
    )


@pytest.mark.asyncio
async def test_structured_generation_keeps_ids_in_source_chunks_only():
    """The answer field is rewritten while source_chunks keeps the raw ids."""
    strategy = StructuredGeneration(config={"model": "test-model"})

    async def fake_chat(prompt, system_prompt=None, chunks=None):
        return (
            '{"answer":"Profit after tax was 472.27 billion [chunk-1].",'
            '"confidence":"high","missing_information":false,'
            '"source_chunks":["chunk-1"]}'
        )

    strategy._ollama_chat = fake_chat  # type: ignore[method-assign]

    result = await strategy.execute(
        {
            "query": "What are the profits of ICICI in fy 25?",
            "context": [
                {
                    "id": "chunk-1",
                    "content": "Profit after tax 472.27 billion.",
                    "document_id": "doc-1",
                    "chunk_index": 0,
                    "metadata": {"filename": "annual-report.pdf"},
                }
            ],
        },
        ExecutionContext(),
    )

    assert result.text == "Profit after tax was 472.27 billion [annual-report.pdf]."
    assert result.citations == ["chunk-1"]


def test_chunk_id_substitution_preserves_markdown_links():
    """A markdown link whose label is a chunk id must survive untouched."""
    strategy = StandardGeneration(config={"model": "test-model"})
    names = {"chunk-1": "annual-report.pdf"}
    text = (
        "See [chunk-1](https://example.com/chunk-1) for detail, "
        "per [chunk-1]."
    )

    cleaned = strategy._replace_chunk_ids_with_document_names(
        text,
        [
            Chunk(
                id="chunk-1",
                content="Profit after tax 472.27 billion.",
                document_id="doc-1",
                chunk_index=0,
                metadata={"filename": names["chunk-1"]},
            )
        ],
    )

    assert "[chunk-1](https://example.com/chunk-1)" in cleaned
    assert cleaned.endswith("per [annual-report.pdf].")


# ---------------------------------------------------------------------------
# Source locators in place of chunk ids
# ---------------------------------------------------------------------------


def _chunk_with(**metadata):
    from packages.shared.types import Chunk

    return Chunk(
        id="chunk-1",
        content="Some evidence text.",
        document_id="doc-1",
        chunk_index=0,
        metadata=metadata,
    )


def test_a_pdf_chunk_cites_its_page():
    strategy = StandardGeneration(config={"model": "test-model"})
    label = strategy._chunk_locator_label(
        _chunk_with(filename="annual-report.pdf", page_start=13, page_end=13)
    )
    assert label == "annual-report.pdf p. 13"


def test_a_page_range_is_rendered_as_a_range():
    strategy = StandardGeneration(config={"model": "test-model"})
    label = strategy._chunk_locator_label(
        _chunk_with(filename="annual-report.pdf", page_start=14, page_end=15)
    )
    assert label == "annual-report.pdf p. 14-15"


def test_a_word_document_cites_lines_because_it_has_no_pages():
    strategy = StandardGeneration(config={"model": "test-model"})
    label = strategy._chunk_locator_label(
        _chunk_with(filename="faqs.docx", line_start=120, line_end=134)
    )
    assert label == "faqs.docx l. 120-134"


def test_an_unpaginated_source_falls_back_to_lines():
    strategy = StandardGeneration(config={"model": "test-model"})
    label = strategy._chunk_locator_label(
        _chunk_with(filename="cards.html", line_start=42, line_end=42)
    )
    assert label == "cards.html l. 42"


def test_a_chunk_without_locators_degrades_to_the_document_name():
    """No locator survived ingestion; the citation must not get worse than before."""
    strategy = StandardGeneration(config={"model": "test-model"})
    assert strategy._chunk_locator_label(_chunk_with(filename="unknown.pdf")) == "unknown.pdf"


def test_chunk_ids_in_answer_text_become_page_citations():
    strategy = StandardGeneration(config={"model": "test-model"})
    cleaned = strategy._finalize_answer_text(
        "Profit rose [chunk-1].",
        chunks=[_chunk_with(filename="annual-report.pdf", page_start=13, page_end=13)],
    )
    assert cleaned == "Profit rose [annual-report.pdf p. 13]."


# ---------------------------------------------------------------------------
# Execution Inspector detail
# ---------------------------------------------------------------------------


def _debug_context() -> ExecutionContext:
    context = ExecutionContext()
    context.metadata["capture_step_details"] = True
    context.metadata["current_step_id"] = "generation-step"
    return context


@pytest.mark.asyncio
@pytest.mark.parametrize(("strategy_class", "response_text"), _STRATEGY_CASES)
async def test_generation_records_its_prompt_for_the_inspector(
    strategy_class,
    response_text,
):
    """The prompt was a local that reached only OpenTelemetry spans; the
    playground had no way to see what the model was actually asked."""
    from packages.core.step_details import collected_step_details

    strategy = strategy_class(config={"model": "test-model"})

    async def fake_chat(prompt, system_prompt=None, chunks=None):
        return response_text

    strategy._ollama_chat = fake_chat  # type: ignore[method-assign]

    context = _debug_context()
    chunks = [Chunk(id="c1", content="Vega is a star.", document_id="d1", chunk_index=0)]
    await strategy.execute(
        {"query": "what is Vega?", "context": chunks},
        context,
    )

    details = collected_step_details(context)
    assert [entry["step_id"] for entry in details] == ["generation-step"]
    sections = {section["title"]: section for section in details[0]["sections"]}

    assert sections["Question"]["content"] == "what is Vega?"
    assert "grounded RAG assistant" in sections["System prompt"]["content"]
    # The user prompt embeds the context block, so the evidence the model saw is
    # recoverable from the recording alone.
    assert "Vega is a star." in sections["User prompt"]["content"]
    assert "Vega is a star." in sections["Context block sent to the model"]["content"]
    assert sections["Answer"]["content"] == "answer"
    assert {"label": "Model", "value": "test-model"} in sections["Model"]["items"]


@pytest.mark.asyncio
@pytest.mark.parametrize(("strategy_class", "response_text"), _STRATEGY_CASES)
async def test_generation_records_nothing_without_the_capture_flag(
    strategy_class,
    response_text,
):
    from packages.core.step_details import collected_step_details

    strategy = strategy_class(config={"model": "test-model"})

    async def fake_chat(prompt, system_prompt=None, chunks=None):
        return response_text

    strategy._ollama_chat = fake_chat  # type: ignore[method-assign]

    context = ExecutionContext()
    context.metadata["current_step_id"] = "generation-step"
    await strategy.execute(
        {"query": "what is Vega?", "context": [Chunk(id="c1", content="x", document_id="d1", chunk_index=0)]},
        context,
    )

    assert collected_step_details(context) == []


@pytest.mark.asyncio
@pytest.mark.parametrize(("strategy_class", "response_text"), _STRATEGY_CASES)
async def test_the_recorded_system_prompt_is_the_one_that_was_sent(
    strategy_class,
    response_text,
):
    """The system prompt is built inside _generate_with_llm; recording it from a
    shared helper is only trustworthy if both paths produce the same string."""
    from packages.core.step_details import collected_step_details

    strategy = strategy_class(config={"model": "test-model"})
    sent: dict[str, object] = {}

    async def fake_chat(prompt, system_prompt=None, chunks=None):
        sent["system_prompt"] = system_prompt
        return response_text

    strategy._ollama_chat = fake_chat  # type: ignore[method-assign]

    context = _debug_context()
    await strategy.execute(
        {"query": "what is Vega?", "context": [Chunk(id="c1", content="x", document_id="d1", chunk_index=0)]},
        context,
    )

    sections = {
        section["title"]: section
        for section in collected_step_details(context)[0]["sections"]
    }
    assert sections["System prompt"]["content"] == sent["system_prompt"]
