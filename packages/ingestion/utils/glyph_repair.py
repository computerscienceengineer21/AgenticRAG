"""Font-aware glyph repair for PDFs with broken symbol encodings.

Some PDFs embed symbols (notably the Indian rupee sign ₹) using legacy fonts that
place the glyph on the wrong character slot and omit a correct ToUnicode mapping.
Every text extractor then emits the wrong codepoint (e.g. ₹ -> "`").

This module repairs such text deterministically by keying on the embedded font
name: a remap is applied ONLY to characters drawn with a matching broken font, so
legitimate occurrences of the source character (in normal or code fonts) are never
altered. The mapping table lives in ``configs/glyph_repair.yaml`` so new broken
fonts can be supported without code changes.
"""

from __future__ import annotations

import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import structlog
import yaml

from packages.ingestion.utils.locators import build_page_boundaries

logger = structlog.get_logger(__name__)

_CONFIG_FILENAME = "glyph_repair.yaml"
_lock = threading.Lock()
_cached_rules: Optional[List["BrokenFontRule"]] = None
_cached_path: Optional[str] = None


@dataclass(frozen=True)
class BrokenFontRule:
    """A single broken-font remap rule."""

    match: Tuple[str, ...]
    remap: Dict[str, str]

    def matches(self, font_name: str) -> bool:
        lowered = (font_name or "").lower()
        return any(fragment in lowered for fragment in self.match)


@dataclass
class RepairStats:
    """Aggregate counters describing a repair pass (for observability)."""

    chars_remapped: int = 0
    fonts_repaired: Dict[str, int] = field(default_factory=dict)

    @property
    def applied(self) -> bool:
        return self.chars_remapped > 0

    def record(self, font_name: str, count: int) -> None:
        if count <= 0:
            return
        self.chars_remapped += count
        self.fonts_repaired[font_name] = self.fonts_repaired.get(font_name, 0) + count


def _default_config_path() -> Optional[Path]:
    """Resolve configs/glyph_repair.yaml from cwd or the project root."""
    candidates = [
        Path("configs") / _CONFIG_FILENAME,
        Path(__file__).resolve().parents[3] / "configs" / _CONFIG_FILENAME,
    ]
    for candidate in candidates:
        if candidate.exists():
            return candidate
    return None


def _parse_rules(raw: Dict[str, Any]) -> List[BrokenFontRule]:
    rules: List[BrokenFontRule] = []
    for entry in (raw or {}).get("broken_fonts", []) or []:
        match = entry.get("match") or []
        remap = entry.get("remap") or {}
        if not match or not remap:
            continue
        normalized_match = tuple(str(fragment).lower() for fragment in match)
        normalized_remap = {str(k): str(v) for k, v in remap.items()}
        rules.append(BrokenFontRule(match=normalized_match, remap=normalized_remap))
    return rules


def load_rules(config_path: Optional[str] = None, *, force_reload: bool = False) -> List[BrokenFontRule]:
    """Load (and cache) broken-font rules from YAML.

    Missing or invalid config yields an empty rule set so repair is simply a no-op.
    """
    global _cached_rules, _cached_path

    path = Path(config_path) if config_path else _default_config_path()
    path_str = str(path) if path else None

    with _lock:
        if not force_reload and _cached_rules is not None and _cached_path == path_str:
            return _cached_rules

        rules: List[BrokenFontRule] = []
        if path and path.exists():
            try:
                with open(path, "r", encoding="utf-8") as f:
                    raw = yaml.safe_load(f) or {}
                rules = _parse_rules(raw)
            except Exception as exc:  # pragma: no cover - defensive: bad config never breaks ingestion
                logger.warning("glyph_repair_config_load_failed", path=path_str, error=str(exc))
                rules = []

        _cached_rules = rules
        _cached_path = path_str
        return rules


def match_broken_font(font_name: str, rules: Optional[List[BrokenFontRule]] = None) -> Optional[Dict[str, str]]:
    """Return the remap table for a font name, or None if it is not a broken font."""
    for rule in rules if rules is not None else load_rules():
        if rule.matches(font_name):
            return rule.remap
    return None


def _repair_span_text(text: str, remap: Dict[str, str]) -> Tuple[str, int]:
    """Apply a remap to span text, returning (new_text, num_chars_remapped)."""
    if not text:
        return text, 0
    count = sum(text.count(src) for src in remap)
    if count == 0:
        return text, 0
    for src, dst in remap.items():
        text = text.replace(src, dst)
    return text, count


def repair_pdf_pages(
    path: str,
    *,
    rules: Optional[List[BrokenFontRule]] = None,
) -> Tuple[str, List[Dict[str, int]], int, RepairStats]:
    """Extract PDF text with PyMuPDF, repairing glyphs from known broken fonts.

    Returns ``(full_text, page_boundaries, num_pages, stats)``. Text is rebuilt from
    the structured ``dict`` output so the embedded font of each span is known and the
    remap stays scoped to broken-font characters only.
    """
    import fitz

    active_rules = rules if rules is not None else load_rules()
    stats = RepairStats()

    doc = fitz.open(path)
    try:
        pages_text: List[str] = []
        for page in doc:
            data = page.get_text("dict")
            line_strings: List[str] = []
            for block in data.get("blocks", []):
                if block.get("type", 0) != 0:
                    continue
                for line in block.get("lines", []):
                    span_parts: List[str] = []
                    for span in line.get("spans", []):
                        span_text = span.get("text", "")
                        font_name = span.get("font", "")
                        remap = match_broken_font(font_name, active_rules)
                        if remap:
                            span_text, remapped = _repair_span_text(span_text, remap)
                            stats.record(font_name, remapped)
                        span_parts.append(span_text)
                    line_strings.append("".join(span_parts))
            pages_text.append("\n".join(line_strings))
        num_pages = doc.page_count
    finally:
        doc.close()

    full_text, page_boundaries = build_page_boundaries(pages_text)
    if stats.applied:
        logger.info(
            "glyph_repair_applied",
            path=path,
            chars_remapped=stats.chars_remapped,
            fonts_repaired=stats.fonts_repaired,
        )
    return full_text.strip(), page_boundaries, num_pages, stats


def detect_broken_fonts(path: str, *, rules: Optional[List[BrokenFontRule]] = None) -> List[str]:
    """Return embedded base-font names in a PDF that match a broken-font rule.

    Lightweight scan used for ingestion routing. Returns an empty list when PyMuPDF
    is unavailable or no broken fonts are present.
    """
    active_rules = rules if rules is not None else load_rules()
    if not active_rules:
        return []

    try:
        import fitz
    except Exception:
        return []

    found: List[str] = []
    try:
        doc = fitz.open(path)
        try:
            for pno in range(doc.page_count):
                for font in doc.get_page_fonts(pno):
                    base_font = str(font[3]) if len(font) > 3 else ""
                    if match_broken_font(base_font, active_rules) and base_font not in found:
                        found.append(base_font)
        finally:
            doc.close()
    except Exception as exc:  # pragma: no cover - defensive
        logger.debug("glyph_repair_font_scan_failed", path=path, error=str(exc))
        return []

    return found
