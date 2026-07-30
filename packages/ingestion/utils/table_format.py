"""Render extracted table grids as markdown pipe tables.

Markdown is the target because it is the only tabular form that survives the whole
downstream path unaltered: ``_build_context_block`` inserts chunk text verbatim, so
pipes reach the model intact, and a pipe table makes row/column membership explicit
in a way a tab- or newline-separated grid does not.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional, Sequence, Tuple

# Segmentation moved to `segments`, which now knows about code and headings too.
# Re-exported here so existing importers keep working.
from packages.ingestion.utils.segments import (  # noqa: F401
    TABLE_MARKER,
    Segment,
    TableSegment,
    split_table_segments,
)


def _clean_cell(value: object) -> str:
    """Normalise one cell to single-line text that cannot break the pipe grid."""
    if value is None:
        return ""
    text = str(value)
    # A newline inside a cell would terminate the markdown row; a literal pipe
    # would invent a column. Both must be neutralised, not dropped.
    text = " ".join(text.split())
    return text.replace("|", "\\|")


def table_to_markdown(
    rows: Sequence[Sequence[object]],
    *,
    caption: Optional[str] = None,
    header: bool = True,
) -> str:
    """Render a row-major grid as a markdown pipe table.

    Args:
        rows: Row-major cells. Ragged rows are padded to the widest row so the
            grid stays rectangular.
        caption: Optional line emitted above the table. Carries the table's
            meaning ("Table 2: BLEU scores"), which is often the only thing that
            makes the numbers interpretable.
        header: Treat the first row as a header. Set False for a continuation
            fragment that has no header of its own.

    Returns:
        The markdown table, or an empty string when there is nothing to render.
    """
    grid = [list(r) for r in rows if r is not None]
    if not grid:
        return ""

    width = max(len(r) for r in grid)
    if width == 0:
        return ""

    lines: List[str] = []
    if caption:
        cleaned = " ".join(str(caption).split())
        if cleaned:
            lines.append(cleaned)

    def render(row: Sequence[object]) -> str:
        cells = [_clean_cell(c) for c in row]
        cells += [""] * (width - len(cells))
        return "| " + " | ".join(cells) + " |"

    if header:
        lines.append(render(grid[0]))
        lines.append("| " + " | ".join(["---"] * width) + " |")
        body = grid[1:]
    else:
        body = grid

    lines.extend(render(row) for row in body)
    return "\n".join(lines)


def html_table_to_markdown(html: str, *, caption: Optional[str] = None) -> str:
    """Convert an HTML ``<table>`` to a markdown pipe table.

    Used where a parser already hands over table structure as HTML and it would
    otherwise be discarded — ``unstructured`` attaches exactly this to every
    ``Table`` element as ``metadata.text_as_html``, and flattening it with
    ``str(element)`` detaches every value from its column.

    Returns an empty string when the markup holds no usable rows.
    """
    if not html or "<" not in html:
        return ""
    try:
        from bs4 import BeautifulSoup
    except ImportError:  # pragma: no cover - bs4 is a declared dependency
        return ""

    soup = BeautifulSoup(html, "html.parser")
    table = soup.find("table") or soup
    rows: List[List[str]] = []
    for tr in table.find_all("tr"):
        cells = tr.find_all(["th", "td"])
        if not cells:
            continue
        rows.append([c.get_text(" ", strip=True) for c in cells])

    if not rows:
        return ""

    if caption is None:
        caption_el = table.find("caption") if hasattr(table, "find") else None
        if caption_el is not None:
            caption = caption_el.get_text(" ", strip=True)

    return table_to_markdown(rows, caption=caption)


def wrap_table_block(markdown: str) -> str:
    """Bracket a rendered table with the marker the chunker splits on."""
    if not markdown.strip():
        return ""
    return f"{TABLE_MARKER}\n{markdown.strip()}\n{TABLE_MARKER}"


@dataclass
class TablePart:
    """One chunk-sized piece of a table, carrying its own header."""

    text: str
    columns: List[str] = field(default_factory=list)
    caption: Optional[str] = None


def _parse_markdown_table(text: str) -> Tuple[Optional[str], List[str], str, List[str]]:
    """Pull a rendered table apart into ``(caption, header, separator, body)``."""
    lines = [ln for ln in text.splitlines() if ln.strip()]
    caption: Optional[str] = None
    if lines and not lines[0].lstrip().startswith("|"):
        caption = lines.pop(0).strip()

    header: List[str] = []
    separator = ""
    body: List[str] = []
    if len(lines) >= 2 and set(lines[1].replace("|", "").replace(" ", "")) <= {"-", ":"}:
        header = [c.strip() for c in lines[0].strip().strip("|").split("|")]
        separator = lines[1]
        body = lines[2:]
    else:
        body = lines

    return caption, header, separator, body


def split_markdown_table(text: str, max_chars: int) -> List[TablePart]:
    """Split a markdown table into parts, repeating the header on each.

    A table under the budget is returned as a single part — the common case, and
    the reason a small fee table stays answerable. Over the budget it splits on row
    boundaries, never mid-row, and every part restates the caption and header so an
    orphaned fragment still says what its columns mean.
    """
    caption, header, separator, body = _parse_markdown_table(text)
    columns = [c for c in header if c]

    if len(text) <= max_chars or not body:
        return [TablePart(text=text.strip(), columns=columns, caption=caption)]

    preamble: List[str] = []
    if caption:
        preamble.append(caption)
    if header:
        preamble.append("| " + " | ".join(header) + " |")
        preamble.append(separator)
    preamble_text = "\n".join(preamble)
    # Budget for rows once the repeated header is accounted for. Floored so a
    # pathologically wide header cannot drive the row budget to zero.
    row_budget = max(max_chars - len(preamble_text), max(200, max_chars // 4))

    parts: List[TablePart] = []
    current: List[str] = []
    size = 0
    for row in body:
        if current and size + len(row) + 1 > row_budget:
            parts.append(
                TablePart(
                    text="\n".join(([preamble_text] if preamble_text else []) + current),
                    columns=columns,
                    caption=caption,
                )
            )
            current = []
            size = 0
        current.append(row)
        size += len(row) + 1

    if current:
        parts.append(
            TablePart(
                text="\n".join(([preamble_text] if preamble_text else []) + current),
                columns=columns,
                caption=caption,
            )
        )

    return parts
