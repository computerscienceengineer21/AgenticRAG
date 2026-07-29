"""Unit tests for document locator utilities."""

from packages.ingestion.utils.locators import (
    build_page_boundaries,
    char_to_line,
    char_to_page,
    enrich_chunk_locators,
    slim_metadata_for_llama,
    slim_metadata_for_nodes,
    slim_metadata_for_storage,
)
from packages.shared.types import Document


def test_build_page_boundaries_joins_with_newlines():
    full_text, boundaries = build_page_boundaries(["aaa", "bbb", "ccc"])

    assert full_text == "aaa\nbbb\nccc"
    assert boundaries == [
        {"page": 1, "char_start": 0, "char_end": 3},
        {"page": 2, "char_start": 4, "char_end": 7},
        {"page": 3, "char_start": 8, "char_end": 11},
    ]


def test_char_to_page_maps_within_and_after_last_page():
    _, boundaries = build_page_boundaries(["page one", "page two"])

    assert char_to_page(0, boundaries) == 1
    assert char_to_page(5, boundaries) == 1
    assert char_to_page(9, boundaries) == 2
    assert char_to_page(100, boundaries) == 2


def test_char_to_line_is_one_based():
    content = "line one\nline two\nline three"

    assert char_to_line(content, 0) == 1
    assert char_to_line(content, 9) == 2
    assert char_to_line(content, len(content)) == 3


def test_enrich_chunk_locators_computes_page_and_line():
    full_text, boundaries = build_page_boundaries(["First page line", "Second page line"])
    doc = Document(
        id="doc-1",
        content=full_text,
        source="/tmp/sample.pdf",
        metadata={"page_boundaries": boundaries, "filename": "sample.pdf"},
    )

    metadata = enrich_chunk_locators(
        doc,
        char_start=0,
        char_end=15,
        base_metadata={"chunk_strategy": "fixed"},
        chunk_text="First page line",
    )

    assert metadata["char_start"] == 0
    assert metadata["char_end"] == 15
    assert metadata["page_start"] == 1
    assert metadata["page_end"] == 1
    assert metadata["line_start"] == 1
    assert metadata["line_end"] == 1
    assert metadata["source"] == "/tmp/sample.pdf"
    assert metadata["filename"] == "sample.pdf"


def test_enrich_chunk_locators_falls_back_to_search():
    doc = Document(
        id="doc-2",
        content="alpha\nbeta\ngamma",
        source="/tmp/doc.txt",
        metadata={},
    )

    metadata = enrich_chunk_locators(
        doc,
        char_start=None,
        char_end=None,
        base_metadata={},
        chunk_text="beta",
    )

    assert metadata["char_start"] == 6
    assert metadata["char_end"] == 10
    assert metadata["line_start"] == 2
    assert metadata["line_end"] == 2
    assert metadata["filename"] == "doc.txt"


def test_slim_metadata_for_nodes_drops_page_boundaries():
    boundaries = [{"page": 1, "char_start": 0, "char_end": 10}] * 50
    slim = slim_metadata_for_nodes(
        {"filename": "sample.pdf", "page_boundaries": boundaries, "corpus_id": "c1"}
    )

    assert "page_boundaries" not in slim
    assert slim["filename"] == "sample.pdf"
    assert slim["corpus_id"] == "c1"


def test_slim_metadata_for_llama_keeps_only_tiny_keys():
    slim = slim_metadata_for_llama(
        {
            "filename": "sample.pdf",
            "corpus_id": "c1",
            "parser_strategy": "unstructured_fast",
            "library": "unstructured",
        }
    )
    assert slim == {"filename": "sample.pdf", "corpus_id": "c1"}


def test_slim_metadata_for_storage_keeps_citation_fields():
    stored = slim_metadata_for_storage(
        {
            "filename": "sample.pdf",
            "page_start": 2,
            "parser_strategy": "unstructured_fast",
            "library": "unstructured",
        }
    )
    assert stored == {"filename": "sample.pdf", "page_start": 2}


def test_enrich_chunk_locators_drops_page_boundaries_from_output():
    full_text, boundaries = build_page_boundaries(["page one", "page two"])
    doc = Document(
        id="doc-3",
        content=full_text,
        source="/tmp/sample.pdf",
        metadata={"page_boundaries": boundaries},
    )

    metadata = enrich_chunk_locators(doc, 0, 7, {"page_boundaries": boundaries})

    assert "page_boundaries" not in metadata
    assert metadata["page_start"] == 1
