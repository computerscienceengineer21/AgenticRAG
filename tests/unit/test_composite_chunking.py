"""Segment detection, composite chunking, and deterministic strategy selection.

Before this suite, three of the registered chunkers could never be selected, the
default document category had no policy at all, and a single chunker failure took the
whole ingestion down. None of that was caught because nothing asserted on selection.
"""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any, Dict, List

import pytest
import yaml

from packages.core.context import ExecutionContext
from packages.ingestion.chunking_agent import ChunkingAgent
from packages.ingestion.decisioning import ClassificationResult, DocumentFeatures
from packages.ingestion.strategies.chunking import CompositeChunking
from packages.ingestion.strategies.parsing import PyMuPDFParser
from packages.ingestion.utils.locators import slim_metadata_for_storage
from packages.ingestion.utils.segments import (
    KIND_CODE,
    KIND_PROSE,
    KIND_SECTION,
    KIND_TABLE,
    TABLE_MARKER,
    segment_inventory,
    split_segments,
)
from packages.orchestration.planner import (
    _chunker_from_signals,
    _prose_handler_from_signals,
)
from packages.shared.types import AgentInput, Chunk, Document

SAMPLES = Path(__file__).resolve().parents[1] / "sample data"
POLICY = Path(__file__).resolve().parents[2] / "configs" / "ingestion_dynamic.yaml"


def _doc(content: str, doc_id: str = "d-1") -> Document:
    return Document(id=doc_id, content=content, metadata={}, source="x.md")


# ---------------------------------------------------------------------------
# Segmentation
# ---------------------------------------------------------------------------


def test_plain_prose_is_a_single_segment():
    segments = split_segments("Just some ordinary prose, no structure at all.")
    assert [s.kind for s in segments] == [KIND_PROSE]


def test_a_table_is_isolated_from_surrounding_prose():
    text = f"before\n\n{TABLE_MARKER}\n| a | b |\n| --- | --- |\n{TABLE_MARKER}\n\nafter"
    kinds = [s.kind for s in split_segments(text)]
    assert kinds == [KIND_PROSE, KIND_TABLE, KIND_PROSE]


def test_a_fenced_code_block_is_isolated_and_kept_whole():
    text = "Run this:\n\n```python\nx = 1\n\ny = 2\n```\n\nThen continue."
    segments = split_segments(text)
    code = [s for s in segments if s.kind == KIND_CODE]
    assert len(code) == 1
    # The blank line inside the fence must not have split it.
    assert "x = 1" in code[0].text and "y = 2" in code[0].text


def test_an_unpaired_fence_does_not_swallow_the_document():
    text = "intro\n\n```python\nx = 1\nand then prose that never closes the fence"
    assert all(s.kind != KIND_CODE for s in split_segments(text))


def test_headings_produce_section_segments():
    text = (
        "# First heading\n" + "Body text for the first section, long enough to count.\n\n"
        "# Second heading\n" + "Body text for the second section, also long enough.\n"
    )
    kinds = [s.kind for s in split_segments(text)]
    assert kinds.count(KIND_SECTION) == 2


def test_a_heading_travels_with_its_body():
    text = "# Fees\nThe joining fee is charged annually and varies by card type.\n"
    section = [s for s in split_segments(text) if s.kind == KIND_SECTION][0]
    assert section.text.startswith("# Fees")
    assert "joining fee" in section.text


def test_offsets_index_back_into_the_original_text():
    """Chunks inherit these offsets, so page and line locators depend on them."""
    text = f"alpha\n\n{TABLE_MARKER}\n| a | b |\n{TABLE_MARKER}\n\n# Head\nbody text here now\n"
    for segment in split_segments(text):
        assert text[segment.start : segment.end].strip().startswith(
            segment.text.splitlines()[0].strip()
        )


def test_segment_inventory_reports_counts_and_shares():
    text = f"prose here\n\n{TABLE_MARKER}\n| a | b |\n{TABLE_MARKER}\n"
    inventory = segment_inventory(split_segments(text))
    assert inventory["counts"][KIND_TABLE] == 1
    assert 0.0 < inventory["shares"][KIND_TABLE] <= 1.0


# ---------------------------------------------------------------------------
# Composite chunking
# ---------------------------------------------------------------------------


def _chunk(content: str, **config: Any) -> List[Chunk]:
    chunker = CompositeChunking(config={"chunk_size": 512, **config})
    return asyncio.run(chunker.execute([_doc(content)], ExecutionContext()))


def test_each_segment_kind_is_routed_to_a_handler():
    text = (
        "# Overview\nSome introductory prose that is long enough to be a section.\n\n"
        "```python\ncode = True\n```\n\n"
        f"{TABLE_MARKER}\n| a | b |\n| --- | --- |\n| 1 | 2 |\n{TABLE_MARKER}\n"
    )
    kinds = {c.metadata.get("segment_kind") for c in _chunk(text)}
    assert KIND_TABLE in kinds
    assert KIND_CODE in kinds


def test_a_code_chunk_is_marked_as_code_not_prose():
    chunks = _chunk("intro\n\n```sql\nSELECT 1;\n```\n\noutro")
    code = [c for c in chunks if c.metadata.get("segment_kind") == KIND_CODE]
    assert code and code[0].metadata["content_type"] == "code"


def test_a_small_table_stays_one_chunk_with_its_header():
    text = f"{TABLE_MARKER}\n| Tenure | Rate |\n| --- | --- |\n| 1 year | 6.70% |\n{TABLE_MARKER}"
    tables = [c for c in _chunk(text) if c.metadata.get("content_type") == "table"]
    assert len(tables) == 1
    assert "| --- |" in tables[0].content


def test_an_oversized_code_block_splits_on_blank_lines_only():
    body = "\n\n".join(f"line_{i} = {i}" for i in range(400))
    chunks = _chunk(f"```python\n{body}\n```", code_max_chars=500)
    code = [c for c in chunks if c.metadata.get("segment_kind") == KIND_CODE]
    assert len(code) > 1
    for chunk in code:
        # No fragment may begin or end mid-statement.
        assert not chunk.content.startswith("=")
        assert not chunk.content.rstrip().endswith("=")


def test_a_document_with_no_structure_still_chunks_as_prose():
    chunks = _chunk("Paragraph one is here.\n\nParagraph two is here.")
    assert chunks
    assert all(c.metadata.get("content_type") == "text" for c in chunks)


def test_semantic_prose_handler_falls_back_rather_than_failing(monkeypatch):
    """Semantic splitting needs the embedding service; an outage must not lose the
    ingestion."""
    import packages.ingestion.strategies.chunking as chunking_module

    class _Boom:
        def __init__(self, *a: Any, **k: Any) -> None:
            raise RuntimeError("ollama is down")

    monkeypatch.setattr(chunking_module, "OllamaEmbedding", _Boom)
    chunks = _chunk("Some prose that would otherwise be split semantically.",
                    prose_handler="semantic")
    assert chunks  # degraded to sentence splitting instead of raising


def test_segment_kind_survives_the_storage_whitelist():
    """`slim_metadata_for_storage` is the effective schema; unlisted keys vanish."""
    kept = slim_metadata_for_storage({"segment_kind": KIND_TABLE, "not_a_real_key": 1})
    assert kept.get("segment_kind") == KIND_TABLE
    assert "not_a_real_key" not in kept


# ---------------------------------------------------------------------------
# Real mixed document
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def icici_chunks() -> List[Chunk]:
    docs = asyncio.run(
        PyMuPDFParser(config={}).execute(
            str(SAMPLES / "icici-bank-ar-2025-boards-report.pdf"), ExecutionContext()
        )
    )
    chunker = CompositeChunking(config={"chunk_size": 512})
    return asyncio.run(chunker.execute(docs, ExecutionContext()))


def test_a_mixed_report_yields_both_table_and_prose_chunks(icici_chunks):
    kinds = {c.metadata.get("segment_kind") for c in icici_chunks}
    assert KIND_TABLE in kinds
    assert kinds & {KIND_PROSE, KIND_SECTION}


def test_every_table_chunk_still_carries_a_header_row(icici_chunks):
    tables = [c for c in icici_chunks if c.metadata.get("content_type") == "table"]
    assert tables
    assert all("| --- |" in c.content for c in tables)


def test_table_chunks_cite_their_own_page(icici_chunks):
    pages = {
        c.metadata.get("page_start")
        for c in icici_chunks
        if c.metadata.get("content_type") == "table"
    }
    assert len(pages) > 1, f"table chunks collapsed onto pages {pages}"


# ---------------------------------------------------------------------------
# Selection
# ---------------------------------------------------------------------------


def _features(**kw: Any) -> DocumentFeatures:
    base: Dict[str, Any] = {
        "path": "x.pdf",
        "extension": "pdf",
        "mime_type": "application/pdf",
        "file_size_bytes": 1000,
    }
    base.update(kw)
    return DocumentFeatures(**base)


def _classification(category: str = "narrative_text", confidence: float = 0.62):
    return ClassificationResult(category=category, confidence=confidence)  # type: ignore[arg-type]


def test_detected_structure_selects_composite_without_an_llm():
    chunker, reason = _chunker_from_signals(
        _features(table_density=0.4), _classification(), ["composite", "fixed"]
    )
    assert chunker == "composite"
    assert "tables" in reason


def test_code_and_headings_also_count_as_structure():
    for kwargs, marker in (
        ({"code_block_density": 0.3}, "code"),
        ({"heading_density": 0.2}, "headings"),
    ):
        chunker, reason = _chunker_from_signals(
            _features(**kwargs), _classification(), ["composite", "fixed"]
        )
        assert chunker == "composite" and marker in reason


def test_a_confident_category_decides_without_an_llm():
    chunker, reason = _chunker_from_signals(
        _features(), _classification("academic_paper", 0.82), ["hierarchical", "semantic"]
    )
    assert chunker == "hierarchical"
    assert "academic_paper" in reason


def test_an_ambiguous_document_defers_to_the_llm():
    """No structure and a low-confidence category is exactly when a view is useful."""
    chunker, reason = _chunker_from_signals(
        _features(), _classification("narrative_text", 0.62), ["fixed", "semantic"]
    )
    assert chunker is None
    assert reason == "ambiguous"


def test_prose_handler_prefers_semantic_only_for_dense_unstructured_text():
    dense = _features(char_density_hint=80, file_size_bytes=10_000)
    assert _prose_handler_from_signals(dense) == "semantic"

    structured = _features(char_density_hint=80, heading_density=0.5)
    assert _prose_handler_from_signals(structured) == "sentence"

    huge = _features(char_density_hint=80, file_size_bytes=50_000_000)
    assert _prose_handler_from_signals(huge) == "sentence"


# ---------------------------------------------------------------------------
# Policy coverage and fallback
# ---------------------------------------------------------------------------


def test_every_category_the_classifier_can_emit_has_a_policy():
    """narrative_text is the default classification and previously had no entry."""
    from packages.ingestion import decisioning

    declared = set(decisioning.DocumentCategory.__args__)  # type: ignore[attr-defined]
    policy = yaml.safe_load(POLICY.read_text())
    assert declared - set(policy["categories"]) == set()


def test_shape_categories_do_not_dictate_the_parser():
    """Category rules outrank extension rules in `IngestionPolicyRouter.route`.

    So a content-shape category listing parsers would send a .txt file to the PDF
    parser. Shape decides the chunker; the file format decides the parser.
    """
    policy = yaml.safe_load(POLICY.read_text())
    for name in ("narrative_text", "faq", "manuals"):
        assert "parsers" not in policy["categories"][name], (
            f"category '{name}' describes content shape, not format, so listing "
            "parsers there overrides the extension's parser"
        )


def test_no_registered_chunker_is_unreachable():
    from packages.core.registry import StrategyRegistry
    from scripts.register_strategies import register_all_strategies

    registry = StrategyRegistry()
    register_all_strategies(registry)
    registered = set(registry.list_strategies_for_type("chunking"))

    policy = yaml.safe_load(POLICY.read_text())
    reachable = set(policy["defaults"]["chunkers"])
    for scope in ("extensions", "categories"):
        for rules in policy[scope].values():
            reachable.update(rules.get("chunkers") or [])

    assert registered - reachable == set()


def test_a_failing_chunker_falls_back_instead_of_failing_the_ingestion():
    from packages.core.registry import StrategyRegistry, ToolRegistry
    from packages.ingestion.strategies.chunking import FixedChunking

    class _AlwaysFails:
        def __init__(self, config: Dict[str, Any]) -> None:
            self.config = config

        async def execute(self, documents, context):
            raise RuntimeError("embedding service unavailable")

    registry = StrategyRegistry()
    registry.register_strategy("chunking", "boom", _AlwaysFails)
    registry.register_strategy("chunking", "fixed", FixedChunking)

    agent = ChunkingAgent(registry, ToolRegistry(), None)
    result = asyncio.run(
        agent.execute(
            AgentInput(
                data=[_doc("Some prose to chunk.")],
                parameters={"strategy": "boom", "fallback_chunkers": ["fixed"]},
            ),
            ExecutionContext(),
        )
    )
    assert result.success
    assert result.data


def test_all_strategies_failing_still_reports_every_error():
    from packages.core.registry import StrategyRegistry, ToolRegistry

    class _AlwaysFails:
        def __init__(self, config: Dict[str, Any]) -> None:
            self.config = config

        async def execute(self, documents, context):
            raise RuntimeError("nope")

    registry = StrategyRegistry()
    registry.register_strategy("chunking", "boom", _AlwaysFails)
    agent = ChunkingAgent(registry, ToolRegistry(), None)
    result = asyncio.run(
        agent.execute(
            AgentInput(data=[_doc("text")], parameters={"strategy": "boom"}),
            ExecutionContext(),
        )
    )
    assert not result.success
    assert "boom" in (result.error or "")
