"""Table fidelity: extraction, rendering, and chunking.

Before this suite existed, tables were flattened into a cell-soup text stream and
nothing noticed, because no test asserted anything about them. The assertions here
are deliberately about *meaning* — that a value still resolves to the right column
— rather than about exact formatting, which is free to change.
"""

from __future__ import annotations

import asyncio
from pathlib import Path

import pytest

from packages.core.context import ExecutionContext
from packages.ingestion.strategies.chunking import TableAwareChunking
from packages.ingestion.strategies.parsing import PyMuPDFParser, _partition_docx
from packages.ingestion.utils.html_extraction import extract_html_to_markdown
from packages.ingestion.utils.table_extract import ExtractedTable, extract_pdf_tables
from packages.ingestion.utils.table_format import (
    TABLE_MARKER,
    html_table_to_markdown,
    split_markdown_table,
    split_table_segments,
    table_to_markdown,
    wrap_table_block,
)
from packages.shared.types import Document

SAMPLES = Path(__file__).resolve().parents[1] / "sample data"


# ---------------------------------------------------------------------------
# Rendering
# ---------------------------------------------------------------------------


def test_table_to_markdown_emits_a_header_separator():
    md = table_to_markdown([["Tenure", "Rate"], ["1 year", "6.70%"]])
    assert md.splitlines() == [
        "| Tenure | Rate |",
        "| --- | --- |",
        "| 1 year | 6.70% |",
    ]


def test_cell_pipes_and_newlines_cannot_break_the_grid():
    """A stray pipe would invent a column; a newline would end the row."""
    md = table_to_markdown([["a", "b"], ["x|y", "line1\nline2"]])
    rows = md.splitlines()
    assert len(rows) == 3
    assert "x\\|y" in rows[2]
    assert "line1 line2" in rows[2]


def test_ragged_rows_are_padded_to_a_rectangle():
    md = table_to_markdown([["a", "b", "c"], ["1"]])
    assert md.splitlines()[-1] == "| 1 |  |  |"


def test_empty_input_renders_nothing():
    assert table_to_markdown([]) == ""
    assert wrap_table_block("") == ""


def test_html_table_to_markdown_keeps_columns_paired():
    html = (
        "<table><tr><th>Tenure</th><th>Rate</th></tr>"
        "<tr><td>1 year</td><td>6.70%</td></tr></table>"
    )
    md = html_table_to_markdown(html)
    assert "| 1 year | 6.70% |" in md


# ---------------------------------------------------------------------------
# Segmenting prose from tables
# ---------------------------------------------------------------------------


def test_document_without_tables_is_one_prose_segment():
    segments = split_table_segments("just some prose")
    assert len(segments) == 1
    assert segments[0].is_table is False


def test_segments_alternate_and_offsets_map_back_to_the_source():
    text = f"before\n\n{TABLE_MARKER}\n| a | b |\n{TABLE_MARKER}\n\nafter"
    segments = split_table_segments(text)
    kinds = [(s.is_table, s.text.strip()) for s in segments]
    assert kinds[0] == (False, "before")
    assert kinds[1] == (True, "| a | b |")
    assert kinds[2] == (False, "after")
    # Offsets must index the original text, or locators resolve to the wrong page.
    for segment in segments:
        assert text[segment.start : segment.end].strip().startswith(
            segment.text.strip().splitlines()[0]
        )


def test_unterminated_marker_does_not_drop_content():
    segments = split_table_segments(f"intro\n{TABLE_MARKER}\n| a | b |")
    assert any(s.is_table and "| a | b |" in s.text for s in segments)


# ---------------------------------------------------------------------------
# Splitting a table that exceeds the budget
# ---------------------------------------------------------------------------


def _big_table(rows: int) -> str:
    grid = [["Tenure", "Rate", "Notes"]]
    grid += [[f"{i} year", f"{i}.50%", "x" * 40] for i in range(1, rows + 1)]
    return table_to_markdown(grid, caption="Interest rates by tenure")


def test_a_table_within_budget_is_never_split():
    parts = split_markdown_table(_big_table(3), 10_000)
    assert len(parts) == 1


def test_an_oversized_table_splits_on_row_boundaries():
    table = _big_table(40)
    parts = split_markdown_table(table, 600)
    assert len(parts) > 1
    # No part may end mid-row.
    for part in parts:
        for line in part.text.splitlines():
            if line.startswith("|"):
                assert line.rstrip().endswith("|")


def test_every_part_of_a_split_table_repeats_caption_and_header():
    """An orphaned fragment of numbers with no column names is unanswerable."""
    parts = split_markdown_table(_big_table(40), 600)
    assert len(parts) > 1
    for part in parts:
        assert "Interest rates by tenure" in part.text
        assert "| Tenure | Rate | Notes |" in part.text
        assert "| --- |" in part.text
        assert part.columns == ["Tenure", "Rate", "Notes"]


def test_no_rows_are_lost_when_splitting():
    table = _big_table(40)
    parts = split_markdown_table(table, 600)
    seen = {
        line
        for part in parts
        for line in part.text.splitlines()
        if line.startswith("| ") and "year" in line
    }
    assert len(seen) == 40


# ---------------------------------------------------------------------------
# Plausibility of detected grids
# ---------------------------------------------------------------------------


def test_a_single_column_or_single_row_is_not_a_table():
    assert not ExtractedTable(page_number=1, rows=[["a"], ["b"]]).is_meaningful()
    assert not ExtractedTable(page_number=1, rows=[["a", "b"]]).is_meaningful()


def test_a_wide_sparse_grid_is_rejected_as_a_figure():
    """Line detection reads the attention heatmaps as 33-56 column grids."""
    wide_sparse = ExtractedTable(
        page_number=1,
        rows=[["x"] + [""] * 39 for _ in range(9)],
    )
    assert not wide_sparse.is_meaningful()


def test_a_narrow_sparse_grid_is_still_a_table():
    """Real fee tables run as low as 42% fill; sparseness alone proves nothing."""
    sparse_fee_table = ExtractedTable(
        page_number=1,
        rows=[["Charge", "Amount"], ["ATM", ""], ["", "Rs 23"], ["DD", "Rs 40"]],
    )
    assert sparse_fee_table.is_meaningful()


# ---------------------------------------------------------------------------
# Real fixtures, end to end
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def socs_document() -> Document:
    docs = asyncio.run(
        PyMuPDFParser(config={}).execute(
            str(SAMPLES / "regular-savings-account-socs.pdf"), ExecutionContext()
        )
    )
    return docs[0]


def test_ruled_pdf_tables_are_detected_with_correct_pairing(socs_document: Document):
    content = socs_document.content
    assert socs_document.metadata.get("table_count", 0) >= 1
    # The label and its value must land in the same row.
    assert "| Eligibility | Resident Indian, >18yrs |" in content


def test_table_text_is_not_also_left_in_the_prose_stream(socs_document: Document):
    """Indexing both copies would leave the flattened, wrong-answer version live."""
    assert socs_document.content.count("Resident Indian, >18yrs") == 1


def test_financial_pdf_keeps_rupee_inside_table_cells():
    docs = asyncio.run(
        PyMuPDFParser(config={}).execute(
            str(SAMPLES / "icici-bank-ar-2025-boards-report.pdf"), ExecutionContext()
        )
    )
    content = docs[0].content
    assert "₹" in content
    # A row of the summary table, with its figures attached to their columns.
    assert "| Net interest income and non-interest income |" in content


def test_docx_tables_use_the_structure_unstructured_already_provides():
    """`str(element)` discards `metadata.text_as_html`, which is already populated."""
    text, meta = _partition_docx(str(SAMPLES / "Mutual Fund FAQs English.docx"))
    assert meta.get("table_count", 0) >= 1
    assert meta.get("table_detector") == "unstructured_text_as_html"
    assert "| --- |" in text


def test_docx_aadhar_row_answers_the_re_kyc_question():
    """The 'No' must stay attached to 'Required to do Re-KYC' for the Aadhar row."""
    text, _meta = _partition_docx(str(SAMPLES / "Mutual Fund FAQs English.docx"))
    aadhar_rows = [
        line
        for line in text.splitlines()
        if line.startswith("|") and "was based on Aadhar" in line
    ]
    assert aadhar_rows, "the Aadhar row was not rendered as a table row"
    assert aadhar_rows[0].rstrip().endswith("| No |")


def test_html_tables_render_as_grids_not_run_on_text():
    out = extract_html_to_markdown(SAMPLES / "icici cards.html")
    body = str(out[0] if isinstance(out, tuple) else out)
    assert "| --- |" in body
    assert "| Interest Charge |" in body


# ---------------------------------------------------------------------------
# Chunking real documents
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def socs_chunks(socs_document: Document):
    chunker = TableAwareChunking(config={"chunk_size": 512})
    return asyncio.run(chunker.execute([socs_document], ExecutionContext()))


def test_tables_become_their_own_chunks(socs_chunks):
    table_chunks = [c for c in socs_chunks if c.metadata.get("content_type") == "table"]
    assert len(table_chunks) >= 1


def test_every_table_chunk_carries_a_header_row(socs_chunks):
    table_chunks = [c for c in socs_chunks if c.metadata.get("content_type") == "table"]
    assert table_chunks
    for chunk in table_chunks:
        assert "| --- |" in chunk.content


def test_table_metadata_survives_the_storage_whitelist(socs_chunks):
    """`slim_metadata_for_storage` is the effective schema — unlisted keys vanish."""
    table_chunks = [c for c in socs_chunks if c.metadata.get("content_type") == "table"]
    assert table_chunks
    chunk = table_chunks[0]
    assert chunk.metadata.get("table_id")
    assert isinstance(chunk.metadata.get("table_columns"), list)
    assert chunk.metadata.get("chunk_strategy") == "table_aware"


def test_table_chunks_cite_their_own_page_not_the_last_one(socs_chunks):
    """Tables are spliced in per page so locators resolve correctly."""
    pages = {
        c.metadata.get("page_start")
        for c in socs_chunks
        if c.metadata.get("content_type") == "table"
    }
    assert len(pages) > 1, f"all table chunks collapsed onto pages {pages}"


def test_a_document_with_no_tables_still_chunks_as_prose():
    doc = Document(
        id="d-1",
        content="Paragraph one.\n\nParagraph two.",
        metadata={},
        source="x.txt",
    )
    chunks = asyncio.run(
        TableAwareChunking(config={"chunk_size": 512}).execute([doc], ExecutionContext())
    )
    assert chunks
    assert all(c.metadata.get("content_type") != "table" for c in chunks)
