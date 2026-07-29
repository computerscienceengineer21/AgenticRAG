"""Unicode-faithful text preservation helpers for parsing.

These helpers keep currency symbols ($, ₹, €, £, ¥), math/Greek letters (σ, δ, ε),
and sub/superscript characters (H₂O, x²) intact through parsing, while still
fixing genuinely broken bytes and pathological whitespace.
"""

from __future__ import annotations

import unicodedata
from pathlib import Path
from typing import Tuple

# Encodings tried in order before falling back to lossy replacement.
_ENCODING_CANDIDATES = ("utf-8", "utf-8-sig", "utf-16", "latin-1")


def preserve_parsed_text(text: str) -> str:
    """Normalize parsed text without dropping meaningful symbols.

    - Applies NFC (canonical) normalization only; never NFKC, which would rewrite
      symbols such as ligatures, fraction slashes, and superscript digits.
    - Normalizes line endings (CRLF/CR -> LF) and strips trailing whitespace per
      line, but never removes non-whitespace characters.
    """
    if not text:
        return text

    normalized = unicodedata.normalize("NFC", text)
    normalized = normalized.replace("\r\n", "\n").replace("\r", "\n")
    lines = [line.rstrip(" \t") for line in normalized.split("\n")]
    return "\n".join(lines)


def detect_encoding_and_read(path: Path) -> Tuple[str, str]:
    """Read a text file, trying strict encodings before lossy replacement.

    Returns ``(text, encoding_used)`` where ``encoding_used`` is the encoding that
    decoded the file, or ``"utf-8+replace"`` when every strict attempt failed.
    """
    raw = Path(path).read_bytes()
    for encoding in _ENCODING_CANDIDATES:
        try:
            return raw.decode(encoding), encoding
        except (UnicodeDecodeError, LookupError):
            continue
    return raw.decode("utf-8", errors="replace"), "utf-8+replace"


def garbled_char_ratio(text: str) -> float:
    """Fraction of genuinely broken characters, ignoring valid Unicode symbols.

    Counts replacement characters, private-use-area codepoints, and control
    characters (excluding tab/newline/carriage return). General non-ASCII content
    such as currency or math symbols is treated as valid.
    """
    if not text:
        return 0.0

    broken = 0
    for char in text:
        if char in ("\t", "\n", "\r"):
            continue
        codepoint = ord(char)
        if char == "\ufffd":
            broken += 1
        elif 0xE000 <= codepoint <= 0xF8FF or 0xF0000 <= codepoint <= 0xFFFFD or 0x100000 <= codepoint <= 0x10FFFD:
            broken += 1
        elif unicodedata.category(char) in ("Cc", "Cf", "Co", "Cn"):
            broken += 1

    return broken / max(len(text), 1)


def is_likely_garbled(text: str) -> bool:
    """True when broken characters exceed a small tolerance."""
    return garbled_char_ratio(text) > 0.05
