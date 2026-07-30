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
from packages.ingestion.utils.span_join import join_spans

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
    subscript_heuristic: Optional[bool] = None,
) -> Tuple[str, List[Dict[str, int]], int, RepairStats]:
    """Extract PDF text with PyMuPDF, repairing glyphs from known broken fonts.

    Returns ``(full_text, page_boundaries, num_pages, stats)``. Text is rebuilt from
    the structured ``dict`` output so the embedded font of each span is known and the
    remap stays scoped to broken-font characters only.

    Args:
        path: PDF path.
        rules: Broken-font remap rules; loaded from config when omitted.
        subscript_heuristic: Infer subscripts from size and baseline. Defaults to
            the ``TABLE_SUBSCRIPT_HEURISTIC_ENABLED`` setting. Superscripts are
            always honoured — PyMuPDF flags those, so no guessing is involved.
    """
    import fitz

    if subscript_heuristic is None:
        try:
            from packages.shared.config import get_settings

            subscript_heuristic = get_settings().table.subscript_heuristic_enabled
        except Exception:  # settings must never break extraction
            subscript_heuristic = True

    pages_text, num_pages, stats = repair_pdf_page_texts(
        path, rules=rules, subscript_heuristic=subscript_heuristic
    )

    full_text, page_boundaries = build_page_boundaries(pages_text)
    if stats.applied:
        logger.info(
            "glyph_repair_applied",
            path=path,
            chars_remapped=stats.chars_remapped,
            fonts_repaired=stats.fonts_repaired,
        )
    return full_text.strip(), page_boundaries, num_pages, stats


def _line_is_inside(line: Dict[str, Any], rects: List[Tuple[float, float, float, float]]) -> bool:
    """Whether a line's midpoint falls within any of the given rectangles."""
    bbox = line.get("bbox")
    if not (isinstance(bbox, (tuple, list)) and len(bbox) >= 4):
        return False
    cx = (float(bbox[0]) + float(bbox[2])) / 2.0
    cy = (float(bbox[1]) + float(bbox[3])) / 2.0
    for x0, y0, x1, y1 in rects:
        if x0 <= cx <= x1 and y0 <= cy <= y1:
            return True
    return False


def repair_pdf_page_texts(
    path: str,
    *,
    rules: Optional[List[BrokenFontRule]] = None,
    subscript_heuristic: Optional[bool] = None,
    exclude_rects: Optional[Dict[int, List[Tuple[float, float, float, float]]]] = None,
) -> Tuple[List[str], int, RepairStats]:
    """Same extraction as :func:`repair_pdf_pages`, but per page.

    Exposed separately so a caller can interleave other per-page content — table
    markdown, for one — *before* page boundaries are computed. Appending content
    after the fact would place it outside every boundary, and its chunks would
    then cite the last page of the document instead of their own.

    Args:
        path: PDF path.
        rules: Broken-font remap rules; loaded from config when omitted.
        subscript_heuristic: See :func:`repair_pdf_pages`.
        exclude_rects: Page index (0-based) to rectangles whose text should be
            skipped. Used to drop a table's region from the prose stream once the
            table is being emitted as markdown, so the same cells are not indexed
            twice — once structured and once as the flattened text that produced
            wrong answers in the first place.

    Returns:
        ``(pages_text, num_pages, stats)``.
    """
    import fitz

    if subscript_heuristic is None:
        try:
            from packages.shared.config import get_settings

            subscript_heuristic = get_settings().table.subscript_heuristic_enabled
        except Exception:  # settings must never break extraction
            subscript_heuristic = True

    active_rules = rules if rules is not None else load_rules()
    stats = RepairStats()

    doc = fitz.open(path)
    try:
        pages_text: List[str] = []
        for page_index, page in enumerate(doc):
            skip_rects = (exclude_rects or {}).get(page_index) or []
            data = page.get_text("dict")
            line_strings: List[str] = []
            for block in data.get("blocks", []):
                if block.get("type", 0) != 0:
                    continue
                for line in block.get("lines", []):
                    if skip_rects and _line_is_inside(line, skip_rects):
                        continue
                    spans = list(line.get("spans", []))
                    span_parts: List[str] = []
                    for span in spans:
                        span_text = span.get("text", "")
                        font_name = span.get("font", "")
                        remap = match_broken_font(font_name, active_rules)
                        if remap:
                            span_text, remapped = _repair_span_text(span_text, remap)
                            stats.record(font_name, remapped)
                        span_parts.append(span_text)
                    # Joined via span metadata rather than plain concatenation so a
                    # raised exponent stays an exponent: "10" + "20" is 10²⁰, not 1020.
                    line_strings.append(
                        join_spans(
                            spans,
                            texts=span_parts,
                            subscript_heuristic=subscript_heuristic,
                        )
                    )
            pages_text.append("\n".join(line_strings))
        num_pages = doc.page_count
    finally:
        doc.close()

    return pages_text, num_pages, stats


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
