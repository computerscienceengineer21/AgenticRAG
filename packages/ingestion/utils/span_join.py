"""Join PyMuPDF text spans without losing sub/superscript meaning.

PyMuPDF hands back one span per run of uniform styling, so ``10²⁰`` arrives as a
``10`` span plus a smaller, raised ``20`` span. Concatenating the two strings
yields ``1020`` — the same characters, an eighteen-order-of-magnitude lie. This
module rebuilds the distinction from the span metadata that extraction already
provides.

Superscripts are reliable: PyMuPDF sets bit 0 of ``span["flags"]``. Subscripts
have **no** flag, so they are inferred from font size plus baseline offset, which
is a heuristic and gated accordingly.

Used by both the prose path (``glyph_repair.repair_pdf_pages``) and the table
cell path (``table_extract``) so a value reads the same whether it was found in
a paragraph or in a table cell.
"""

from __future__ import annotations

from typing import Any, Dict, List, Mapping, Sequence

# PyMuPDF span flag bits: 1=superscript, 2=italic, 4=serifed, 8=mono, 16=bold.
_FLAG_SUPERSCRIPT = 1

_SUPERSCRIPT_MAP = {
    "0": "⁰", "1": "¹", "2": "²", "3": "³", "4": "⁴",
    "5": "⁵", "6": "⁶", "7": "⁷", "8": "⁸", "9": "⁹",
    "+": "⁺", "-": "⁻", "=": "⁼", "(": "⁽", ")": "⁾", "n": "ⁿ", "i": "ⁱ",
}

_SUBSCRIPT_MAP = {
    "0": "₀", "1": "₁", "2": "₂", "3": "₃", "4": "₄",
    "5": "₅", "6": "₆", "7": "₇", "8": "₈", "9": "₉",
    "+": "₊", "-": "₋", "=": "₌", "(": "₍", ")": "₎",
}

# A span must be meaningfully smaller than the line's dominant size before its
# baseline offset is allowed to mean anything. 0.85 keeps ordinary mixed-weight
# text (10pt next to 9.9pt, which the corpus is full of) out of the heuristic.
_SIZE_RATIO = 0.85

# Baseline shift, in points, before a smaller span counts as lowered. Guards
# against rounding noise in the reported origin.
_BASELINE_EPSILON = 0.3


# Ordinal suffixes are raised for typographic reasons only — "1ˢᵗ July" means
# exactly "1st July". Marking them would add noise to every business document
# without conveying anything, so they pass through unchanged.
_TYPOGRAPHIC_SUPERSCRIPTS = frozenset({"st", "nd", "rd", "th"})


def _translate(text: str, table: Mapping[str, str], fallback_prefix: str) -> str:
    """Render text in a script form, or mark it when no glyph exists.

    Unicode only covers digits and a handful of symbols, so a subscript word
    like ``model`` cannot be transliterated. Those fall back to a marker
    (``d_model``, ``x^abc``), which is still unambiguous — unlike ``dmodel``.
    """
    if text and all(ch in table for ch in text):
        return "".join(table[ch] for ch in text)
    return f"{fallback_prefix}{text}"


def _render_superscript(text: str) -> str:
    if text.strip().lower() in _TYPOGRAPHIC_SUPERSCRIPTS:
        return text
    return _translate(text, _SUPERSCRIPT_MAP, "^")


def _dominant_size(spans: Sequence[Mapping[str, Any]]) -> float:
    """The body text size for a line: the size covering the most characters.

    Character-weighted rather than a plain max, so a line that is *entirely*
    small print (a footnote) treats its own size as normal and nothing in it is
    mistaken for a script mark.
    """
    weights: Dict[float, int] = {}
    for span in spans:
        size = round(float(span.get("size", 0.0)), 1)
        weights[size] = weights.get(size, 0) + len(span.get("text", ""))
    if not weights:
        return 0.0
    return max(weights.items(), key=lambda kv: (kv[1], kv[0]))[0]


def _baseline(span: Mapping[str, Any]) -> float:
    """Baseline y for a span. Larger y is further down the page in PDF space."""
    origin = span.get("origin")
    if isinstance(origin, (tuple, list)) and len(origin) >= 2:
        return float(origin[1])
    bbox = span.get("bbox")
    if isinstance(bbox, (tuple, list)) and len(bbox) >= 4:
        return float(bbox[3])
    return 0.0


def join_spans(
    spans: Sequence[Mapping[str, Any]],
    *,
    texts: Sequence[str] | None = None,
    subscript_heuristic: bool = True,
) -> str:
    """Join one line's spans, preserving sub/superscript meaning.

    Args:
        spans: PyMuPDF span dicts from ``page.get_text("dict")``.
        texts: Optional replacement text per span, positionally aligned with
            ``spans``. Lets a caller apply glyph repair first without this
            module needing to know about fonts.
        subscript_heuristic: Enable baseline-based subscript detection. Off
            leaves lowered spans as plain text, matching the previous behaviour.

    Returns:
        The joined line. Byte-identical to ``"".join(...)`` when the line
        contains no script marks, which is the overwhelming majority of lines.
    """
    if not spans:
        return ""

    values = list(texts) if texts is not None else [s.get("text", "") for s in spans]

    superscript_at = [bool(int(s.get("flags", 0)) & _FLAG_SUPERSCRIPT) for s in spans]
    subscript_at = [False] * len(spans)

    if subscript_heuristic:
        dominant = _dominant_size(spans)
        if dominant > 0:
            # Baseline of the body text, to measure other spans against.
            base_lines = [
                _baseline(s)
                for s in spans
                if round(float(s.get("size", 0.0)), 1) == dominant
            ]
            if base_lines:
                base = max(base_lines)
                for i, span in enumerate(spans):
                    if superscript_at[i]:
                        continue
                    size = float(span.get("size", 0.0))
                    if size >= dominant * _SIZE_RATIO:
                        continue
                    if _baseline(span) > base + _BASELINE_EPSILON:
                        subscript_at[i] = True

    if not any(superscript_at) and not any(subscript_at):
        return "".join(values)

    parts: List[str] = []
    for i, value in enumerate(values):
        if superscript_at[i]:
            parts.append(_render_superscript(value))
        elif subscript_at[i]:
            parts.append(_translate(value, _SUBSCRIPT_MAP, "_"))
        else:
            parts.append(value)
    return "".join(parts)
