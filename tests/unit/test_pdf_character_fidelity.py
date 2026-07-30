"""Character fidelity of the PDF text path.

This is a regression guard, not a feature test. PyMuPDF is the chosen PDF parser
specifically because it preserves currency, Greek and sub/superscript glyphs that
other extractors drop — pdfplumber was removed from the dependencies for exactly
that reason. Nothing that touches extraction may quietly erode that.

The counts below were measured against the real fixtures. If one drops, a symbol
stopped surviving extraction and answers quoting it will be wrong. Do not lower a
count to make a red test pass.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest

from packages.ingestion.utils.glyph_repair import repair_pdf_pages
from packages.ingestion.utils.span_join import join_spans

SAMPLES = Path(__file__).resolve().parents[1] / "sample data"

# Minimum occurrences that must survive extraction, per fixture. Minimums rather
# than exact counts so unrelated extraction improvements are not blocked.
_EXPECTED_CHARS = {
    "icici-bank-ar-2025-boards-report.pdf": {"₹": 11, "’": 149, "•": 87, "–": 23},
    "Mutual Fund FAQs English.pdf": {"₹": 4, "÷": 1, "–": 12},
    "Fixed Deposit NRI English.pdf": {"₹": 2, "–": 4, "—": 4},
    "Personal Savings Account English.pdf": {"₹": 3, "’": 5},
    "1706.03762v7.pdf": {"√": 5, "×": 5, "π": 2, "β": 2, "–": 10},
    "Concepts.pdf": {"•": 2136, "$": 165, "“": 14},
}


def _extract(name: str) -> str:
    text, _boundaries, _pages, _stats = repair_pdf_pages(str(SAMPLES / name))
    return text


@pytest.fixture(scope="module")
def attention_text() -> str:
    return _extract("1706.03762v7.pdf")


@pytest.mark.parametrize("filename", sorted(_EXPECTED_CHARS))
def test_special_characters_survive_extraction(filename: str):
    text = _extract(filename)
    missing = {
        char: (expected, text.count(char))
        for char, expected in _EXPECTED_CHARS[filename].items()
        if text.count(char) < expected
    }
    assert not missing, (
        f"{filename}: special characters lost during extraction "
        f"{{char: (expected_min, actual)}} = {missing}. See this module's docstring."
    )


def test_rupee_glyph_repair_still_applies():
    """The broken-font remap for ₹ is the original reason this layer exists."""
    _text, _b, _p, stats = repair_pdf_pages(
        str(SAMPLES / "icici-bank-ar-2025-boards-report.pdf")
    )
    assert stats.applied
    assert stats.chars_remapped > 0


# ---------------------------------------------------------------------------
# Sub/superscript recovery
# ---------------------------------------------------------------------------


def test_superscript_exponents_are_not_flattened(attention_text: str):
    """`1.0 · 10²⁰` must not collapse to `1.0 · 1020`.

    This is the corruption that made table answers wrong by 18 orders of
    magnitude: the digits survived, the exponent semantics did not.
    """
    assert "10²⁰" in attention_text
    assert "1.0 · 1020" not in attention_text


def test_subscript_identifiers_keep_their_separator(attention_text: str):
    """`d_k` must not read as `dk`, and `x₁` must not read as `x1`."""
    assert "d_k" in attention_text
    assert "x₁" in attention_text


def test_ordinal_suffixes_are_left_alone():
    """Raised ordinals are typography, not meaning — "1st July" stays plain."""
    text = _extract("regular-savings-account-socs.pdf")
    assert "^st" not in text
    assert re.search(r"1st\s+July", text)


# ---------------------------------------------------------------------------
# join_spans unit behaviour (synthetic spans — no PDF needed)
# ---------------------------------------------------------------------------


def _span(text: str, *, size: float = 10.0, flags: int = 4, baseline: float = 100.0):
    return {"text": text, "size": size, "flags": flags, "origin": (0.0, baseline)}


def test_plain_text_is_joined_byte_identically():
    """The common case must be untouched — no incidental reformatting."""
    spans = [_span("Interest "), _span("charges "), _span("apply.")]
    assert join_spans(spans) == "Interest charges apply."


def test_superscript_flag_drives_digit_translation():
    spans = [_span("10"), _span("20", size=7.0, flags=5)]
    assert join_spans(spans) == "10²⁰"


def test_unmappable_superscript_falls_back_to_a_marker():
    """Unicode has no raised `Q`, so mark it rather than silently inline it."""
    spans = [_span("W"), _span("Q", size=7.0, flags=5)]
    assert join_spans(spans) == "W^Q"


def test_subscript_needs_both_smaller_size_and_lower_baseline():
    lowered = [_span("x"), _span("1", size=7.0, baseline=102.0)]
    assert join_spans(lowered) == "x₁"

    # Same size as the body text: not a script mark, just small type.
    same_size = [_span("x"), _span("1", size=10.0, baseline=102.0)]
    assert join_spans(same_size) == "x1"

    # Smaller but sitting on the body baseline: not lowered, so not a subscript.
    same_baseline = [_span("x"), _span("1", size=7.0, baseline=100.0)]
    assert join_spans(same_baseline) == "x1"


def test_subscript_heuristic_can_be_disabled():
    spans = [_span("x"), _span("1", size=7.0, baseline=102.0)]
    assert join_spans(spans, subscript_heuristic=False) == "x1"


def test_an_all_small_line_is_not_treated_as_script():
    """A footnote set entirely in 7pt is normal text at its own scale."""
    spans = [
        _span("Terms ", size=7.0, baseline=300.0),
        _span("apply", size=7.0, baseline=300.0),
    ]
    assert join_spans(spans) == "Terms apply"


def test_glyph_repaired_text_is_used_when_supplied():
    """Callers repair fonts first; the joiner must honour the repaired strings."""
    spans = [_span("`"), _span("500")]
    assert join_spans(spans, texts=["₹", "500"]) == "₹500"
