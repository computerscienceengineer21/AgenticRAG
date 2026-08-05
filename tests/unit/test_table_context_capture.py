"""Tests for carrying a table's caption and legend in from the surrounding prose.

A table segment is only the grid, so the sentence above it and the legend below it
are outside it. For a table of bare ``C``/``M`` codes that legend is the sole text
saying what the cells mean — lose it and the table is both unfindable and
uninterpretable, however well the grid itself was extracted.
"""

from __future__ import annotations

import pytest

from packages.ingestion.utils.segments import (
    TABLE_MARKER,
    split_table_segments,
    surrounding_text,
)
from packages.table_query.artifacts import (
    TableArtifact,
    caption_from_preamble,
    notes_from_epilogue,
    notes_near_table,
    schema_description,
)
from packages.table_query.catalog import CatalogEntry

# The real shape of page 13 of the ICICI board's report, which is the case that
# exposed every defect this module addresses.
ICICI_PREAMBLE = """BOARD'S REPORT
78 | Annual Report 2024-25
Composition of committees of the Directors as on March 31, 2025 is as follows:"""

ICICI_EPILOGUE = """C: Chairperson
M: Member
1 In respect of Review Committee (Gross Principal Outstanding > Rs. 750.0 million) for \
identification & classification of wilful defaulters, any two Independent Directors \
constitute the quorum along with the Managing Director & CEO.
The terms of reference of the Board committees as mentioned above, their composition \
and attendance of the respective Members at the various committee meetings held during \
fiscal 2025 are set out below:
II. Audit Committee"""


# ---------------------------------------------------------------------------
# Windowing
# ---------------------------------------------------------------------------


def test_the_window_reaches_text_on_both_sides_of_a_table():
    document = f"Caption above.\n{TABLE_MARKER}\n| a | b |\n| 1 | 2 |\n{TABLE_MARKER}\nLegend below."
    segment = next(s for s in split_table_segments(document) if s.is_table)

    preamble, epilogue = surrounding_text(document, segment)

    assert preamble == "Caption above."
    assert epilogue == "Legend below."


def test_the_window_never_contains_a_marker():
    """A caller must not have to filter markers back out."""
    document = (
        f"{TABLE_MARKER}\n| x |\n{TABLE_MARKER}\nbetween\n"
        f"{TABLE_MARKER}\n| y |\n{TABLE_MARKER}\nafter"
    )
    segments = [s for s in split_table_segments(document) if s.is_table]

    for segment in segments:
        preamble, epilogue = surrounding_text(document, segment)
        assert TABLE_MARKER not in preamble
        assert TABLE_MARKER not in epilogue


def test_a_table_at_the_very_start_or_end_yields_empty_windows():
    document = f"{TABLE_MARKER}\n| a |\n| 1 |\n{TABLE_MARKER}"
    segment = next(s for s in split_table_segments(document) if s.is_table)

    assert surrounding_text(document, segment) == ("", "")


def test_the_window_is_bounded():
    document = f"{'x' * 5000}\n{TABLE_MARKER}\n| a |\n{TABLE_MARKER}\n{'y' * 5000}"
    segment = next(s for s in split_table_segments(document) if s.is_table)

    preamble, epilogue = surrounding_text(document, segment, before=100, after=100)

    assert len(preamble) <= 100
    assert len(epilogue) <= 100


def test_an_empty_document_is_handled():
    document = f"{TABLE_MARKER}\n| a |\n{TABLE_MARKER}"
    segment = next(s for s in split_table_segments(document) if s.is_table)

    assert surrounding_text("", segment) == ("", "")


# ---------------------------------------------------------------------------
# Caption
# ---------------------------------------------------------------------------


def test_the_icici_caption_is_recovered():
    assert (
        caption_from_preamble(ICICI_PREAMBLE)
        == "Composition of committees of the Directors as on March 31, 2025 is as follows:"
    )


def test_the_caption_is_the_last_line_not_the_first():
    """Headers and page furniture sit above the caption, not below it."""
    assert caption_from_preamble("Section 4\n\nRevenue by region") == "Revenue by region"


def test_a_paragraph_is_not_a_caption():
    assert caption_from_preamble("x" * 400) is None


def test_a_table_row_is_not_a_caption():
    """When the window overlaps a preceding table, its rows must not be taken."""
    assert caption_from_preamble("| a | b |") is None


def test_no_preamble_yields_no_caption():
    assert caption_from_preamble("") is None
    assert caption_from_preamble("   \n  \n") is None


# ---------------------------------------------------------------------------
# Legend and footnotes
# ---------------------------------------------------------------------------


def test_the_icici_legend_is_recovered_and_stops_at_the_body_text():
    notes = notes_from_epilogue(ICICI_EPILOGUE)

    assert notes[0] == "C: Chairperson"
    assert notes[1] == "M: Member"
    assert notes[2].startswith("1 In respect of Review Committee")
    assert len(notes) == 3
    assert not any("terms of reference" in note for note in notes)


def test_ordinary_prose_after_a_table_yields_nothing():
    """The common case: a table followed by a paragraph, not a legend."""
    assert notes_from_epilogue("The table above shows the fee schedule for FY25.") == []


def test_a_long_line_with_a_colon_is_not_a_legend_entry():
    text = "Note: " + "x" * 300
    assert notes_from_epilogue(text) == []


def test_a_footnote_may_be_long():
    """Footnotes explain, so they run long; they are admitted on their marker."""
    notes = notes_from_epilogue("* " + "x" * 300)

    assert len(notes) == 1


def test_collection_stops_at_a_blank_line_once_started():
    notes = notes_from_epilogue("C: Chairperson\n\nAn unrelated paragraph: it continues.")

    assert notes == ["C: Chairperson"]


def test_leading_blank_lines_are_skipped():
    assert notes_from_epilogue("\n\nC: Chairperson") == ["C: Chairperson"]


def test_a_following_table_ends_collection():
    assert notes_from_epilogue("C: Chairperson\n| a | b |") == ["C: Chairperson"]


def test_note_count_is_capped():
    text = "\n".join(f"K{i}: value {i}" for i in range(40))

    assert len(notes_from_epilogue(text)) == 8


def test_no_epilogue_yields_no_notes():
    assert notes_from_epilogue("") == []


# ---------------------------------------------------------------------------
# What ends up embedded and prompted
# ---------------------------------------------------------------------------


def _committee_artifact(**overrides) -> TableArtifact:
    defaults = dict(
        table_id="t98",
        document_id="doc-1",
        path="/tmp/t98.parquet",
        columns=["name", "audit", "credit"],
        dtypes={"name": "str", "audit": "str", "credit": "str"},
        row_count=12,
        caption="Composition of committees of the Directors as on March 31, 2025",
        page=13,
        sample_rows=[["Pradeep Kumar Sinha", "", "M"]],
        notes=["C: Chairperson", "M: Member"],
    )
    defaults.update(overrides)
    return TableArtifact(**defaults)


def test_the_embedded_text_now_names_the_table_and_decodes_its_cells():
    """This is the text retrieval matches on, and the reason the query failed."""
    description = schema_description(_committee_artifact())

    assert "Queryable table: Composition of committees" in description
    assert "C: Chairperson" in description
    assert "M: Member" in description


def test_the_legend_precedes_the_sample_rows():
    description = schema_description(_committee_artifact())

    assert description.index("C: Chairperson") < description.index("Sample rows:")


def test_a_table_without_notes_is_described_exactly_as_before():
    description = schema_description(_committee_artifact(notes=[]))

    assert "Notes from the surrounding text:" not in description


def test_the_sql_prompt_schema_carries_the_legend():
    """Counting 'C' is meaningless unless the prompt knows C is a chairperson."""
    entry = CatalogEntry(
        table_id="t98",
        document_id="doc-1",
        artifact_path="/tmp/t98.parquet",
        schema_text="Queryable table: Committees\nColumns:\n  - name (str)",
        columns=["name"],
        notes=["C: Chairperson", "M: Member"],
    )

    assert "C: Chairperson" in entry.prompt_schema()


def test_the_legend_is_not_repeated_when_the_schema_text_already_has_it():
    entry = CatalogEntry(
        table_id="t98",
        document_id="doc-1",
        artifact_path="/tmp/t98.parquet",
        schema_text="Columns:\n  - name (str)\nNotes from the surrounding text:\n  C: Chairperson",
        columns=["name"],
        notes=["C: Chairperson"],
    )

    assert entry.prompt_schema().count("C: Chairperson") == 1


def test_an_entry_without_notes_is_unchanged():
    entry = CatalogEntry(
        table_id="t1",
        document_id="doc-1",
        artifact_path="/tmp/t1.parquet",
        schema_text="Columns:\n  - name (str)",
        columns=["name"],
    )

    assert entry.prompt_schema() == "Columns:\n  - name (str)"


# ---------------------------------------------------------------------------
# Proximity: the legend is not always after the table
# ---------------------------------------------------------------------------


def test_a_legend_below_the_table_is_preferred():
    """The common layout, and the one adjacency already handled."""
    notes = notes_near_table("Some heading", "C: Chairperson\nM: Member")

    assert notes == ["C: Chairperson", "M: Member"]


def test_a_legend_stranded_before_the_grid_is_still_found():
    """Two-column reflow puts the ICICI legend ~2,500 chars ahead of its rows."""
    preamble = (
        "Composition of committees of the Directors as on March 31, 2025 is as follows:\n"
        "C: Chairperson\n"
        "M: Member\n"
        "1 In respect of Review Committee, any two Independent Directors form a quorum.\n"
        "\n"
        "the utilization of proceeds of a public or rights issue and making\n"
        "appropriate recommendations to the Board to take steps in this matter,\n"
    )
    epilogue = "BOARD'S REPORT\nAnnual Report 2024-25 | 79\nreasons for substantial defaults,"

    notes = notes_near_table(preamble, epilogue)

    assert notes[0] == "C: Chairperson"
    assert notes[1] == "M: Member"


def test_the_run_nearest_the_grid_wins_when_the_preamble_holds_several():
    earlier = "A: Alpha\nB: Beta\n\nbody prose here.\n"
    nearer = "C: Chairperson\nM: Member\n"

    notes = notes_near_table(earlier + nearer, "ordinary following prose.")

    assert notes == ["C: Chairperson", "M: Member"]


def test_a_single_stray_line_above_is_not_taken_as_a_legend():
    """One "Note: ..." sentence in body prose is not a legend."""
    assert notes_near_table("Note: figures are unaudited.", "plain prose") == []


def test_ordinary_prose_on_both_sides_yields_nothing():
    assert notes_near_table("A paragraph of text.", "Another paragraph.") == []


def test_an_adjacent_legend_below_beats_one_above():
    notes = notes_near_table("X: Excluded\nY: Yes\n", "C: Chairperson\nM: Member")

    assert notes == ["C: Chairperson", "M: Member"]


def test_a_run_appearing_only_after_body_prose_below_is_not_adjacent():
    """It belongs to whatever follows, not to this table."""
    epilogue = "The terms of reference are set out below.\n\nA: Alpha\nB: Beta"

    assert notes_from_epilogue(epilogue) == []
