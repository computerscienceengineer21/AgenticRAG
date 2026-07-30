"""Hybrid PDF table extraction: structure from geometry, characters from PyMuPDF.

A table extractor has to do two separable jobs — find the cell grid, and read the
text in each cell. Libraries are not equally good at both. pdfplumber finds grids
well but mangles currency, Greek and sub/superscript glyphs, which is why it was
removed from this project's dependencies. PyMuPDF reads characters faithfully
(with ``glyph_repair`` on top) but its grid detection only handles ruled tables.

So this module splits the two jobs. A detector supplies **cell rectangles only**;
every character is then read by PyMuPDF clipped to those rectangles, through the
same fidelity-aware span joiner the prose path uses. No detector ever contributes
text, so a detector's character handling cannot affect the output.

Detection cascades: PyMuPDF's own ``find_tables`` first (no extra dependency, and
it handles the ruled bank/policy tables that dominate this corpus), then
pdfplumber for geometry alone if it happens to be installed, then nothing.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

import structlog

from packages.ingestion.utils.glyph_repair import (
    BrokenFontRule,
    load_rules,
    match_broken_font,
)
from packages.ingestion.utils.span_join import join_spans

logger = structlog.get_logger(__name__)

Rect = Tuple[float, float, float, float]

# Plausibility bounds for a detected grid, calibrated against this corpus: no
# genuine table exceeds 11 columns, while misdetected figures run 33-56.
_IMPLAUSIBLE_COLS = 40
_WIDE_COLS = 20
_WIDE_MIN_FILL = 0.6


@dataclass
class ExtractedTable:
    """One table located on one page, with its text already read faithfully."""

    page_number: int  # 1-based, matching the locator convention
    rows: List[List[str]]
    caption: Optional[str] = None
    detector: str = "unknown"
    bbox: Optional[Rect] = None

    @property
    def row_count(self) -> int:
        return len(self.rows)

    @property
    def col_count(self) -> int:
        return max((len(r) for r in self.rows), default=0)

    @property
    def cell_count(self) -> int:
        return self.row_count * self.col_count

    @property
    def fill_ratio(self) -> float:
        total = self.cell_count
        if total == 0:
            return 0.0
        filled = sum(1 for row in self.rows for cell in row if cell.strip())
        return filled / total

    def is_meaningful(self) -> bool:
        """Whether this looks like a real table rather than detector noise.

        A single column is a list and a single row is a heading; neither benefits
        from table treatment.

        The width guards exist because line-based detection reads figures as
        tables — the attention heatmaps in ``1706.03762v7.pdf`` come back as
        33-56 column grids at 18-37% fill. Measured against the corpus, every
        genuine table tops out at 11 columns, so width is the discriminator.
        Fill ratio alone is not: real sparse fee tables run as low as 42%.
        """
        if self.row_count < 2 or self.col_count < 2:
            return False
        if self.fill_ratio * self.cell_count < self.col_count:
            return False
        if self.col_count > _IMPLAUSIBLE_COLS:
            return False
        if self.col_count > _WIDE_COLS and self.fill_ratio < _WIDE_MIN_FILL:
            return False
        return True


@dataclass
class TableExtractionStats:
    """What ran, and what did not — so silent degradation stays visible."""

    detector_used: Optional[str] = None
    tables_found: int = 0
    pdfplumber_available: bool = False
    degraded_reason: Optional[str] = None
    per_detector: Dict[str, int] = field(default_factory=dict)


def _cell_text(
    page: Any,
    rect: Rect,
    *,
    rules: Optional[List[BrokenFontRule]],
    subscript_heuristic: bool,
) -> str:
    """Read one cell's text with PyMuPDF, preserving glyphs and script marks.

    This is the fidelity half of the hybrid. Clipping to the cell rectangle is what
    lets geometry come from elsewhere while text still comes from the parser chosen
    for faithful symbol extraction.
    """
    import fitz

    data = page.get_text("dict", clip=fitz.Rect(rect))
    line_texts: List[str] = []
    for block in data.get("blocks", []):
        if block.get("type", 0) != 0:
            continue
        for line in block.get("lines", []):
            spans = list(line.get("spans", []))
            if not spans:
                continue
            repaired: List[str] = []
            for span in spans:
                text = span.get("text", "")
                remap = match_broken_font(span.get("font", ""), rules)
                if remap:
                    for src, dst in remap.items():
                        text = text.replace(src, dst)
                repaired.append(text)
            line_texts.append(
                join_spans(spans, texts=repaired, subscript_heuristic=subscript_heuristic)
            )
    # Cells wrap, so join wrapped lines with a space rather than a newline: the
    # markdown renderer would otherwise have to collapse it anyway.
    return " ".join(t.strip() for t in line_texts if t.strip()).strip()


def _rows_from_cell_grid(
    page: Any,
    grid: Sequence[Sequence[Optional[Rect]]],
    *,
    rules: Optional[List[BrokenFontRule]],
    subscript_heuristic: bool,
) -> List[List[str]]:
    """Turn a grid of cell rectangles into a grid of faithfully-read strings."""
    rows: List[List[str]] = []
    for row in grid:
        rows.append(
            [
                _cell_text(
                    page, rect, rules=rules, subscript_heuristic=subscript_heuristic
                )
                if rect is not None
                else ""
                for rect in row
            ]
        )
    return rows


def _pymupdf_cell_grids(page: Any) -> List[Tuple[List[List[Optional[Rect]]], Rect]]:
    """Detect tables with PyMuPDF, returning cell rectangles only."""
    try:
        found = page.find_tables()
    except Exception as exc:  # detection must never break ingestion
        logger.debug("pymupdf_find_tables_failed", error=str(exc))
        return []

    grids: List[Tuple[List[List[Optional[Rect]]], Rect]] = []
    for table in getattr(found, "tables", []) or []:
        grid: List[List[Optional[Rect]]] = []
        for row in getattr(table, "rows", []) or []:
            grid.append([tuple(c) if c is not None else None for c in row.cells])
        if grid:
            grids.append((grid, tuple(table.bbox)))
    return grids


def _pdfplumber_cell_grids(
    path: str, page_index: int
) -> List[Tuple[List[List[Optional[Rect]]], Rect]]:
    """Detect tables with pdfplumber, returning cell rectangles only.

    Deliberately never calls ``extract_text``/``extract_tables`` — pdfplumber is
    used here purely as a geometry oracle, so its known problems with symbols and
    sub/superscripts cannot reach the output.
    """
    try:
        import pdfplumber
    except ImportError:
        return []

    grids: List[Tuple[List[List[Optional[Rect]]], Rect]] = []
    try:
        with pdfplumber.open(path) as pdf:
            page = pdf.pages[page_index]
            for table in page.find_tables():
                by_row: Dict[float, List[Rect]] = {}
                for cell in table.cells or []:
                    if cell is None:
                        continue
                    x0, top, x1, bottom = cell
                    by_row.setdefault(round(float(top), 1), []).append(
                        (float(x0), float(top), float(x1), float(bottom))
                    )
                grid = [
                    [c for c in sorted(cells, key=lambda r: r[0])]
                    for _top, cells in sorted(by_row.items())
                ]
                if grid:
                    grids.append(
                        (
                            [list(row) for row in grid],
                            tuple(float(v) for v in table.bbox),
                        )
                    )
    except Exception as exc:
        logger.debug("pdfplumber_geometry_failed", error=str(exc))
        return []
    return grids


_CAPTION_LEAD = re.compile(
    r"^(table|exhibit|figure|annexure|schedule|chart)\s*[-–]?\s*\d", re.IGNORECASE
)


def _is_caption_like(line: str) -> bool:
    """Whether a line above a table plausibly describes it.

    Deliberately strict. A misattributed caption is worse than none — labelling a
    fee table "15.5%" invents meaning the document never asserted — so anything
    that is mostly digits, punctuation, or too short to be a description is
    rejected.
    """
    text = line.strip()
    if len(text) < 3 or len(text) > 300:
        return False
    if _CAPTION_LEAD.match(text):
        return True
    letters = sum(1 for c in text if c.isalpha())
    if letters < 12:
        return False
    # A row of figures that happens to sit above the grid is not a caption.
    digits = sum(1 for c in text if c.isdigit())
    if digits > letters:
        return False
    return text.endswith(":") or letters >= 20


def _caption_above(page: Any, bbox: Rect, *, max_gap: float = 34.0) -> Optional[str]:
    """Find a caption sitting just above a table.

    The caption often carries the only thing that makes the cells interpretable
    ("₹ in billion", "Training Cost (FLOPs)"), and it lives outside the grid, so it
    has to be picked up separately.
    """
    try:
        import fitz

        x0, y0, x1, _y1 = bbox
        band = fitz.Rect(x0 - 6, max(0.0, y0 - max_gap), x1 + 6, y0 - 1)
        text = page.get_text("text", clip=band).strip()
    except Exception:
        return None
    if not text:
        return None

    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    if not lines:
        return None

    # A "Table 2: …" lead wins wherever it sits in the band, since captions wrap
    # and the nearest line is then the caption's tail, not its start.
    for i, line in enumerate(lines):
        if _CAPTION_LEAD.match(line):
            return " ".join(lines[i:])[:300]

    candidate = lines[-1]
    return candidate if _is_caption_like(candidate) else None


def extract_pdf_tables(
    path: str,
    *,
    rules: Optional[List[BrokenFontRule]] = None,
    subscript_heuristic: Optional[bool] = None,
    allow_pdfplumber_geometry: Optional[bool] = None,
) -> Tuple[List[ExtractedTable], TableExtractionStats]:
    """Extract every table in a PDF, structure and text sourced separately.

    Args:
        path: PDF path.
        rules: Broken-font remap rules; loaded from config when omitted.
        subscript_heuristic: Infer subscripts from size/baseline. Defaults to the
            ``TABLE_SUBSCRIPT_HEURISTIC_ENABLED`` setting.
        allow_pdfplumber_geometry: Permit the pdfplumber geometry fallback.
            Defaults to the ``TABLE_PDFPLUMBER_GEOMETRY_FALLBACK`` setting.

    Returns:
        ``(tables, stats)``. An empty list simply means no table was detected;
        ``stats.degraded_reason`` records why, so a missing detector is visible
        rather than silent.
    """
    import fitz

    if subscript_heuristic is None or allow_pdfplumber_geometry is None:
        try:
            from packages.shared.config import get_settings

            table_settings = get_settings().table
            if subscript_heuristic is None:
                subscript_heuristic = table_settings.subscript_heuristic_enabled
            if allow_pdfplumber_geometry is None:
                allow_pdfplumber_geometry = table_settings.pdfplumber_geometry_fallback
        except Exception:
            subscript_heuristic = True if subscript_heuristic is None else subscript_heuristic
            allow_pdfplumber_geometry = (
                True if allow_pdfplumber_geometry is None else allow_pdfplumber_geometry
            )

    active_rules = rules if rules is not None else load_rules()
    stats = TableExtractionStats()

    try:
        import pdfplumber  # noqa: F401

        stats.pdfplumber_available = True
    except ImportError:
        stats.pdfplumber_available = False

    tables: List[ExtractedTable] = []
    doc = fitz.open(path)
    try:
        for page_index, page in enumerate(doc):
            grids = _pymupdf_cell_grids(page)
            detector = "pymupdf"

            if not grids and allow_pdfplumber_geometry and stats.pdfplumber_available:
                grids = _pdfplumber_cell_grids(path, page_index)
                detector = "pdfplumber_geometry"

            for grid, bbox in grids:
                rows = _rows_from_cell_grid(
                    page,
                    grid,
                    rules=active_rules,
                    subscript_heuristic=bool(subscript_heuristic),
                )
                table = ExtractedTable(
                    page_number=page_index + 1,
                    rows=rows,
                    caption=_caption_above(page, bbox),
                    detector=detector,
                    bbox=bbox,
                )
                if table.is_meaningful():
                    tables.append(table)
                    stats.per_detector[detector] = stats.per_detector.get(detector, 0) + 1
    finally:
        doc.close()

    stats.tables_found = len(tables)
    stats.detector_used = max(stats.per_detector, key=stats.per_detector.get) if stats.per_detector else None

    if not tables:
        if not stats.pdfplumber_available and allow_pdfplumber_geometry:
            # The historical failure mode was a bare `except ImportError` that
            # returned nothing and logged nothing, which is why table handling
            # appeared to work for months while doing nothing at all.
            stats.degraded_reason = "no_tables_found_and_pdfplumber_geometry_unavailable"
            logger.info(
                "table_extraction_found_nothing",
                path=path,
                pdfplumber_available=False,
                detail="ruled-table detection found no grid; install pdfplumber to add "
                "geometry detection for borderless tables",
            )
        else:
            stats.degraded_reason = "no_tables_found"

    return tables, stats
