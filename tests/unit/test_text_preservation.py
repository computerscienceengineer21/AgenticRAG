from __future__ import annotations

import pytest

from packages.ingestion.utils.text_preservation import (
    detect_encoding_and_read,
    is_likely_garbled,
    preserve_parsed_text,
)


@pytest.mark.parametrize(
    "symbol_text",
    [
        "The fund taxes gains above ₹1.25 lakh at 12.50%.",
        "Premium of $100 or €90 or £80 or ¥500.",
        "Volatility is denoted by σ, drift by δ, and error by ε.",
        "Water is H₂O and the area scales as x².",
    ],
)
def test_preserve_parsed_text_keeps_symbols_verbatim(symbol_text: str) -> None:
    assert preserve_parsed_text(symbol_text) == symbol_text


def test_preserve_parsed_text_normalizes_line_endings_and_trailing_space() -> None:
    raw = "first line  \r\nsecond ₹line\t\rthird"
    assert preserve_parsed_text(raw) == "first line\nsecond ₹line\nthird"


def test_preserve_parsed_text_uses_nfc_not_nfkc() -> None:
    # Superscript two must survive (NFKC would rewrite it to a plain "2").
    assert preserve_parsed_text("x²") == "x²"
    # Decomposed e + combining acute should compose to a single NFC codepoint.
    assert preserve_parsed_text("e\u0301") == "é"


def test_detect_encoding_and_read_prefers_utf8(tmp_path) -> None:
    path = tmp_path / "sample.txt"
    path.write_text("σ costs ₹100", encoding="utf-8")
    text, encoding = detect_encoding_and_read(path)
    assert text == "σ costs ₹100"
    assert encoding == "utf-8"


def test_detect_encoding_and_read_handles_utf16(tmp_path) -> None:
    path = tmp_path / "sample.txt"
    path.write_text("δ value ¥50", encoding="utf-16")
    text, encoding = detect_encoding_and_read(path)
    assert "δ value ¥50" in text


def test_is_likely_garbled_false_for_valid_symbols() -> None:
    assert is_likely_garbled("₹1.25 lakh, σ, δ, ε, H₂O, x²") is False


def test_is_likely_garbled_true_for_replacement_chars() -> None:
    assert is_likely_garbled("\ufffd\ufffd\ufffd broken \ufffd text \ufffd") is True
