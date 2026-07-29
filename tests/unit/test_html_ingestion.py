from __future__ import annotations

from pathlib import Path

import pytest

from packages.core.context import ExecutionContext
from packages.ingestion.strategies.chunking import HtmlAwareChunking
from packages.ingestion.strategies.parsing import HtmlParser
from packages.ingestion.utils.html_extraction import (
    extract_html_to_markdown,
    extract_links_from_markdown,
    split_markdown_sections,
)
from packages.shared.types import Document

SAMPLE_HTML = Path(__file__).resolve().parents[1] / "sample data" / "icici cards.html"


@pytest.fixture(scope="module")
def extracted_markdown() -> str:
    text, _meta = extract_html_to_markdown(SAMPLE_HTML)
    return text


def test_extract_html_strips_scripts_and_navigation(extracted_markdown: str) -> None:
    lowered = extracted_markdown.lower()
    assert "megamenu" not in lowered
    assert "recaptcha" not in lowered
    assert "document.cookie" not in lowered
    assert len(extracted_markdown) < 500_000


def test_extract_html_keeps_credit_card_content(extracted_markdown: str) -> None:
    assert "Sapphiro" in extracted_markdown
    assert "Coral" in extracted_markdown or "credit card" in extracted_markdown.lower()
    assert "Lounge access" in extracted_markdown or "lounge" in extracted_markdown.lower()


def test_extract_html_includes_page_title(extracted_markdown: str) -> None:
    assert "Credit Card" in extracted_markdown
    assert extracted_markdown.startswith("# ")


def test_split_markdown_sections_finds_card_sections(extracted_markdown: str) -> None:
    sections = split_markdown_sections(extracted_markdown)
    assert sections
    joined_paths = " | ".join(path for path, _ in sections)
    assert "Sapphiro" in joined_paths or any("Sapphiro" in body for _, body in sections)


@pytest.mark.asyncio
async def test_html_parser_produces_markdown_document() -> None:
    parser = HtmlParser(config={})
    docs = await parser.execute(str(SAMPLE_HTML), ExecutionContext())
    assert len(docs) == 1
    doc = docs[0]
    assert doc.metadata["library"] == "html_extraction"
    assert doc.metadata["chunking_hint"] == "html_aware"
    assert doc.metadata["output_format"] == "markdown"
    assert "Sapphiro" in doc.content


@pytest.mark.asyncio
async def test_html_aware_chunking_adds_section_context() -> None:
    parser = HtmlParser(config={})
    docs = await parser.execute(str(SAMPLE_HTML), ExecutionContext())

    chunker = HtmlAwareChunking(config={"chunk_size": 1024, "overlap": 50})
    chunks = await chunker.execute(docs, ExecutionContext())

    assert chunks
    assert all(chunk.metadata.get("chunk_strategy") == "html_aware" for chunk in chunks)
    sapphiro_chunks = [chunk for chunk in chunks if "Sapphiro" in chunk.content]
    assert sapphiro_chunks
    assert any("[" in chunk.content and "]" in chunk.content for chunk in sapphiro_chunks)


def test_extract_html_includes_clickable_links(extracted_markdown: str) -> None:
    _, meta = extract_html_to_markdown(SAMPLE_HTML)
    assert meta.get("canonical_url")
    assert "icici.bank.in" in str(meta.get("canonical_url"))
    links = extract_links_from_markdown(extracted_markdown)
    assert links
    assert any("sapphiro" in link["href"].lower() or "Sapphiro" in link["text"] for link in links)


@pytest.mark.asyncio
async def test_html_aware_chunking_stores_link_metadata() -> None:
    parser = HtmlParser(config={})
    docs = await parser.execute(str(SAMPLE_HTML), ExecutionContext())
    chunker = HtmlAwareChunking(config={"chunk_size": 2048, "overlap": 50})
    chunks = await chunker.execute(docs, ExecutionContext())

    linked_chunks = [chunk for chunk in chunks if chunk.metadata.get("links")]
    assert linked_chunks
    sapphiro = next(
        (chunk for chunk in linked_chunks if any("Sapphiro" in str(link.get("text")) for link in chunk.metadata["links"])),
        None,
    )
    assert sapphiro is not None
    assert sapphiro.metadata.get("source_url")
    assert sapphiro.metadata["source_url"].startswith("http")


@pytest.mark.asyncio
async def test_html_aware_chunking_on_manual_document() -> None:
    doc = Document(
        id="doc-1",
        content="# Products\n\n## Sapphiro\n\nLounge access and golf rounds.\n\n## Coral\n\nEveryday rewards.",
        metadata={"page_title": "ICICI Credit Cards"},
    )
    chunker = HtmlAwareChunking(config={"chunk_size": 512})
    chunks = await chunker.execute([doc], ExecutionContext())

    assert len(chunks) >= 2
    assert any("Sapphiro" in chunk.content for chunk in chunks)
    assert any("ICICI Credit Cards" in chunk.content for chunk in chunks)
