"""Tests for presentation blocks, and above all for what they refuse to show.

A chart states a number far more confidently than a sentence does, so the interesting
behaviour here is rejection: a figure that appears in no source must not reach the
user inside a bar someone will read off a screen.
"""

from __future__ import annotations

import pytest

from packages.generation.presentation import (
    blocks_from_table_result,
    evidence_numbers,
    normalize_blocks,
    verify_blocks,
)

EVIDENCE = [
    "Fee revenue was 1,077.68 crore in FY25, up from 902.10 crore in FY24.",
    "The northern region contributed ₹2.5 lakh to the total.",
]


def _kpi(label: str, value: str) -> dict:
    return {"kind": "kpi", "label": label, "value": value}


# ---------------------------------------------------------------------------
# Verification
# ---------------------------------------------------------------------------


def test_a_figure_present_in_the_evidence_is_kept():
    kept, dropped = verify_blocks(
        [_kpi("FY25 fee revenue", "1,077.68 crore")], evidence_texts=EVIDENCE
    )

    assert len(kept) == 1
    assert dropped == []


def test_a_figure_present_in_no_source_is_dropped():
    kept, dropped = verify_blocks(
        [_kpi("FY25 fee revenue", "2,500.00 crore")], evidence_texts=EVIDENCE
    )

    assert kept == []
    assert "2500.00" in dropped[0]["reason"]


def test_the_drop_reason_names_the_offending_figure():
    """The inspector has to be able to say what was withheld, and why."""
    _, dropped = verify_blocks(
        [_kpi("Total", "9,999")], evidence_texts=EVIDENCE
    )

    assert dropped[0]["title"] == "Total"
    assert "appear in no source" in dropped[0]["reason"]


def test_a_wrong_figure_anywhere_in_a_table_drops_the_whole_block():
    block = {
        "kind": "table",
        "title": "Fees",
        "columns": ["Year", "Fees"],
        "rows": [["FY25", "1,077.68"], ["FY24", "888.88"]],
    }

    kept, dropped = verify_blocks([block], evidence_texts=EVIDENCE)

    assert kept == []
    assert "888.88" in dropped[0]["reason"]


def test_a_figure_in_a_title_is_checked_too():
    """'Revenue up 41%' is a claim wherever it sits."""
    kept, _ = verify_blocks(
        [{"kind": "callout", "title": "Revenue reached 4,321.00", "text": "note"}],
        evidence_texts=EVIDENCE,
    )

    assert kept == []


def test_chart_series_values_are_checked():
    block = {
        "kind": "bar",
        "title": "Fees",
        "series": [{"name": "crore", "points": [{"x": "FY25", "y": 7777.77}]}],
    }

    kept, _ = verify_blocks([block], evidence_texts=EVIDENCE)

    assert kept == []


def test_separators_and_spelling_do_not_matter():
    """'1,077.68' in a document must support '1077.68' in a block."""
    kept, _ = verify_blocks(
        [_kpi("Fees", "1077.68")], evidence_texts=EVIDENCE
    )

    assert len(kept) == 1


def test_a_scaled_amount_matches_its_base_value():
    """₹2.5 lakh in the source supports 250000 in a chart."""
    kept, _ = verify_blocks(
        [{"kind": "bar", "series": [{"name": "n", "points": [{"x": "North", "y": 250000}]}]}],
        evidence_texts=EVIDENCE,
    )

    assert len(kept) == 1


def test_small_ordinary_numbers_do_not_need_evidence():
    """Years, ranks and counts would otherwise reject correct blocks constantly."""
    kept, _ = verify_blocks(
        [{"kind": "timeline", "events": [{"date": "2024", "label": "Q3 review"}]}],
        evidence_texts=EVIDENCE,
    )

    assert len(kept) == 1


def test_a_block_with_no_numbers_is_kept():
    kept, _ = verify_blocks(
        [{"kind": "callout", "title": "Scope", "text": "Figures cover fee income only."}],
        evidence_texts=EVIDENCE,
    )

    assert len(kept) == 1


def test_an_unknown_block_kind_is_dropped():
    """The renderer would have nothing to do with it."""
    kept, dropped = verify_blocks(
        [{"kind": "sankey", "title": "Flows"}], evidence_texts=EVIDENCE
    )

    assert kept == []
    assert "unknown block kind" in dropped[0]["reason"]


def test_trusted_blocks_skip_verification():
    """Their numbers came from the query engine, not from a context window."""
    computed = {"kind": "table", "columns": ["x"], "rows": [["4242.42"]]}

    kept, dropped = verify_blocks(
        [], evidence_texts=EVIDENCE, trusted_blocks=[computed]
    )

    assert kept == [computed]
    assert dropped == []


def test_verification_with_no_evidence_drops_every_numeric_block():
    kept, dropped = verify_blocks([_kpi("Fees", "1,077.68")], evidence_texts=[])

    assert kept == []
    assert len(dropped) == 1


def test_block_count_is_capped():
    blocks = [{"kind": "callout", "title": f"note {i}", "text": "x"} for i in range(20)]

    kept, _ = verify_blocks(blocks, evidence_texts=EVIDENCE)

    assert len(kept) == 6


# ---------------------------------------------------------------------------
# Evidence indexing
# ---------------------------------------------------------------------------


def test_evidence_numbers_records_both_spelling_and_value():
    found = evidence_numbers(["The fee was ₹2.5 lakh."])

    assert "2.5" in found
    assert "250000" in found


def test_accounting_negatives_are_understood():
    found = evidence_numbers(["Net position (1,234) for the year."])

    assert "-1234" in found


# ---------------------------------------------------------------------------
# Blocks built from a computed result set
# ---------------------------------------------------------------------------


def test_a_result_set_becomes_a_table():
    blocks = blocks_from_table_result(
        ["branch", "fee"], [["BR1", 250.0], ["BR2", 300.0]], title="Fees by branch"
    )

    table = blocks[0]
    assert table["kind"] == "table"
    assert table["columns"] == ["branch", "fee"]
    assert table["rows"] == [["BR1", "250.0"], ["BR2", "300.0"]]


def test_a_label_and_measure_result_also_becomes_a_bar():
    blocks = blocks_from_table_result(["branch", "fee"], [["BR1", 250.0], ["BR2", 300.0]])

    kinds = [block["kind"] for block in blocks]
    assert kinds == ["table", "bar"]
    assert blocks[1]["series"][0]["points"] == [
        {"x": "BR1", "y": 250.0},
        {"x": "BR2", "y": 300.0},
    ]


def test_a_non_numeric_second_column_yields_no_chart():
    blocks = blocks_from_table_result(
        ["branch", "status"], [["BR1", "open"], ["BR2", "closed"]]
    )

    assert [block["kind"] for block in blocks] == ["table"]


def test_a_single_row_result_yields_no_chart():
    """One bar is a number with decoration."""
    blocks = blocks_from_table_result(["branch", "fee"], [["BR1", 250.0]])

    assert [block["kind"] for block in blocks] == ["table"]


def test_a_wide_result_yields_only_a_table():
    blocks = blocks_from_table_result(
        ["a", "b", "c"], [["1", "2", "3"], ["4", "5", "6"]]
    )

    assert [block["kind"] for block in blocks] == ["table"]


def test_an_empty_result_yields_nothing():
    assert blocks_from_table_result(["a"], []) == []
    assert blocks_from_table_result([], [["x"]]) == []


def test_table_rows_are_capped():
    rows = [[f"BR{i}", "1"] for i in range(200)]

    blocks = blocks_from_table_result(["branch", "fee"], rows)

    assert len(blocks[0]["rows"]) == 50


# ---------------------------------------------------------------------------
# Normalising what the model returned
# ---------------------------------------------------------------------------


def test_normalize_drops_unknown_kinds_not_the_whole_list():
    blocks = normalize_blocks(
        [
            {"kind": "kpi", "label": "Fees", "value": "1,077.68"},
            {"kind": "wormhole", "title": "?"},
            "not even a dict",
        ]
    )

    assert [block["kind"] for block in blocks] == ["kpi"]


def test_normalize_coerces_series_points_and_skips_bad_ones():
    blocks = normalize_blocks(
        [
            {
                "kind": "line",
                "series": [
                    {
                        "name": "fees",
                        "points": [
                            {"x": "FY24", "y": 902.1},
                            {"x": "FY25", "y": "not a number"},
                            {"x": "FY26"},
                        ],
                    }
                ],
            }
        ]
    )

    assert blocks[0]["series"][0]["points"] == [{"x": "FY24", "y": 902.1}]


def test_normalize_returns_nothing_for_a_non_list():
    assert normalize_blocks({"kind": "kpi"}) == []
    assert normalize_blocks(None) == []
