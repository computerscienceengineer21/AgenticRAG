from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from packages.ingestion.utils.glyph_repair import (
    BrokenFontRule,
    detect_broken_fonts,
    load_rules,
    match_broken_font,
    repair_pdf_pages,
)

ICICI_PDF = Path("tests/sample data/icici-bank-ar-2025-boards-report.pdf")
RUPEE = "\u20b9"


def test_load_rules_includes_rupee_font() -> None:
    rules = load_rules(force_reload=True)
    assert any("rupee" in r.match for r in rules)


def test_match_broken_font_matches_subset_rupee_font() -> None:
    remap = match_broken_font("QFXNRC+Rupee")
    assert remap is not None
    assert remap.get("`") == RUPEE


def test_match_broken_font_ignores_normal_fonts() -> None:
    assert match_broken_font("QHVURC+Mulish-ExtraLight") is None
    assert match_broken_font("Helvetica") is None


class _FakePage:
    def __init__(self, blocks: list) -> None:
        self._blocks = blocks

    def get_text(self, mode: str = "text"):
        assert mode == "dict"
        return {"blocks": self._blocks}


class _FakeDoc:
    def __init__(self, pages: list) -> None:
        self._pages = pages
        self.page_count = len(pages)

    def __iter__(self):
        return iter(self._pages)

    def close(self) -> None:
        pass


def _span(text: str, font: str) -> dict:
    return {"text": text, "font": font}


def test_repair_is_scoped_to_broken_font(monkeypatch) -> None:
    # One span uses the broken rupee font (backtick == ₹), another uses a normal
    # font where a backtick is a legitimate character and must be preserved.
    page = _FakePage(
        [
            {
                "type": 0,
                "lines": [
                    {"spans": [_span("`100 crore", "ABCDEF+Rupee")]},
                    {"spans": [_span("run `npm test` now", "ABCDEF+Mulish")]},
                ],
            }
        ]
    )
    fake_fitz = SimpleNamespace(open=lambda path: _FakeDoc([page]))
    monkeypatch.setitem(sys.modules, "fitz", fake_fitz)

    text, _boundaries, num_pages, stats = repair_pdf_pages("ignored.pdf")

    assert num_pages == 1
    assert f"{RUPEE}100 crore" in text
    assert "run `npm test` now" in text  # legit backticks untouched
    assert stats.chars_remapped == 1
    assert stats.applied is True


def test_repair_noop_without_rules(monkeypatch) -> None:
    page = _FakePage(
        [{"type": 0, "lines": [{"spans": [_span("`100", "ABCDEF+Rupee")]}]}]
    )
    fake_fitz = SimpleNamespace(open=lambda path: _FakeDoc([page]))
    monkeypatch.setitem(sys.modules, "fitz", fake_fitz)

    text, _b, _n, stats = repair_pdf_pages("ignored.pdf", rules=[])
    assert "`100" in text
    assert stats.applied is False


def test_detect_broken_fonts_returns_empty_without_rules(monkeypatch) -> None:
    assert detect_broken_fonts("anything.pdf", rules=[]) == []


# --- Integration tests pinned to the real ICICI annual report PDF ---

requires_pdf = pytest.mark.skipif(
    not ICICI_PDF.exists(), reason="ICICI sample PDF not available"
)


@requires_pdf
def test_icici_pdf_detects_rupee_font() -> None:
    pytest.importorskip("fitz")
    fonts = detect_broken_fonts(str(ICICI_PDF))
    assert any("rupee" in f.lower() for f in fonts)


@requires_pdf
def test_icici_pdf_recovers_rupee_sign() -> None:
    pytest.importorskip("fitz")
    text, _boundaries, num_pages, stats = repair_pdf_pages(str(ICICI_PDF))
    assert num_pages > 0
    assert f"{RUPEE} in billion" in text
    assert "`" not in text  # no broken backticks remain
    assert stats.chars_remapped > 0
