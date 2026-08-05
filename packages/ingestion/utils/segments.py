"""Split document text into typed segments so each can be chunked on its own terms.

A real document is not homogeneous. A bank's annual report is fifty tables
interleaved with forty pages of prose; a runbook is headed sections wrapped around
code blocks. Choosing one chunking policy for the whole file is therefore always a
compromise — sentence splitting shreds a table, and table-safe splitting treats prose
as undifferentiated sentences.

This module answers the prior question: *what is this region of the document?* Callers
then route each region to a handler that suits it.

Detection is ordered by confidence. Table markers are emitted by the parsers
themselves, so they are exact. Fenced code is near-exact. Headings are a heuristic and
run last, and anything left over stays prose — the safe default, since treating prose
as prose is never wrong.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import List

# Delimits a table inside an otherwise-prose document. Emitted by the parsers, so
# unlike the other segment kinds this one needs no guessing.
TABLE_MARKER = "--- TABLE ---"

# Segment kinds.
KIND_TABLE = "table"
KIND_CODE = "code"
KIND_SECTION = "section"
KIND_PROSE = "prose"

_FENCE_RE = re.compile(r"^[ \t]*(```|~~~)", re.MULTILINE)
_HEADING_RE = re.compile(r"^[ \t]*#{1,6}[ \t]+\S", re.MULTILINE)

# A heading run must have some substance before it is worth isolating; otherwise a
# document of one-line headings produces a chunk per line.
_MIN_SECTION_CHARS = 40


@dataclass
class Segment:
    """A contiguous run of document text of a single kind.

    ``start``/``end`` index the *original* document, not the segment, so chunks built
    from a segment still resolve page and line locators. Losing that mapping makes
    every citation from a mixed document point at the wrong place.
    """

    text: str
    start: int
    end: int
    kind: str = KIND_PROSE

    @property
    def is_table(self) -> bool:
        return self.kind == KIND_TABLE


# Retained name from when segmentation only knew about tables.
TableSegment = Segment


def _emit(text: str, start: int, end: int, kind: str) -> List[Segment]:
    """Build a segment, dropping it when it holds nothing but whitespace."""
    body = text[start:end]
    if not body.strip():
        return []
    return [Segment(text=body.strip(), start=start, end=end, kind=kind)]


def split_table_segments(text: str) -> List[Segment]:
    """Split text into table and non-table segments.

    Keys off the marker the parsers emit around every rendered table, so the caller
    does not have to re-detect tables. Text with no markers comes back as a single
    prose segment, keeping the caller's code path identical for ordinary documents.
    """
    if not text:
        return []
    if TABLE_MARKER not in text:
        return [Segment(text=text, start=0, end=len(text), kind=KIND_PROSE)]

    segments: List[Segment] = []
    cursor = 0
    marker_len = len(TABLE_MARKER)

    while cursor < len(text):
        open_at = text.find(TABLE_MARKER, cursor)
        if open_at == -1:
            segments.extend(_emit(text, cursor, len(text), KIND_PROSE))
            break

        segments.extend(_emit(text, cursor, open_at, KIND_PROSE))

        close_at = text.find(TABLE_MARKER, open_at + marker_len)
        body_start = open_at + marker_len
        if close_at == -1:
            # Unterminated marker: treat the remainder as a table rather than
            # dropping it, so no content is lost to a malformed block.
            segments.extend(_emit(text, body_start, len(text), KIND_TABLE))
            break

        segments.extend(_emit(text, body_start, close_at, KIND_TABLE))
        cursor = close_at + marker_len

    return segments


def surrounding_text(
    document: str,
    segment: Segment,
    *,
    before: int = 400,
    after: int = 400,
) -> tuple[str, str]:
    """Return the prose immediately before and after a table segment.

    A table segment is exactly what lies between the markers, which means the
    sentence introducing the table and the legend explaining its cells both fall
    outside it. For a grid of bare ``C`` and ``M`` values that legend is the only
    thing that says what the table is *about*, so a description built from the
    segment alone is unfindable and uninterpretable.

    Segment offsets index the original document, so this is a slice rather than a
    re-parse.

    Args:
        document: The full document text the segment came from.
        segment: The table segment to look around.
        before: How many characters of preceding text to return.
        after: How many characters of following text to return.

    Returns:
        ``(preamble, epilogue)``, each stripped, either possibly empty. Markers are
        excluded so a caller never has to filter them out.
    """
    if not document:
        return "", ""

    marker_len = len(TABLE_MARKER)
    # `segment.start` points at the body, i.e. just past the opening marker.
    open_at = max(0, segment.start - marker_len)
    preamble = document[max(0, open_at - before) : open_at]

    # `segment.end` points at the closing marker.
    close_end = min(len(document), segment.end + marker_len)
    epilogue = document[close_end : close_end + after]

    return (
        preamble.replace(TABLE_MARKER, " ").strip(),
        epilogue.replace(TABLE_MARKER, " ").strip(),
    )


def _split_code_segments(text: str, offset: int) -> List[Segment]:
    """Isolate fenced code blocks within a prose run."""
    fences = list(_FENCE_RE.finditer(text))
    if len(fences) < 2:
        return [Segment(text=text, start=offset, end=offset + len(text), kind=KIND_PROSE)]

    segments: List[Segment] = []
    cursor = 0
    # Fences pair up: open, close, open, close. An unpaired trailing fence is left
    # as prose rather than swallowing the rest of the document as code.
    for opening, closing in zip(fences[0::2], fences[1::2]):
        segments.extend(_emit(text, cursor, opening.start(), KIND_PROSE))
        end_of_block = text.find("\n", closing.end())
        end_of_block = len(text) if end_of_block == -1 else end_of_block + 1
        segments.extend(_emit(text, opening.start(), end_of_block, KIND_CODE))
        cursor = end_of_block

    segments.extend(_emit(text, cursor, len(text), KIND_PROSE))

    # Re-base onto the original document.
    for segment in segments:
        segment.start += offset
        segment.end += offset
    return segments


def _split_heading_segments(text: str, offset: int) -> List[Segment]:
    """Split a prose run on markdown headings.

    Each heading is kept with the body that follows it, so a section's title travels
    with its content instead of being stranded at the end of the previous chunk.
    """
    headings = list(_HEADING_RE.finditer(text))
    if not headings:
        return [Segment(text=text, start=offset, end=offset + len(text), kind=KIND_PROSE)]

    segments: List[Segment] = []
    # Anything before the first heading is ordinary prose.
    if headings[0].start() > 0:
        segments.extend(_emit(text, 0, headings[0].start(), KIND_PROSE))

    bounds = [m.start() for m in headings] + [len(text)]
    for start, end in zip(bounds, bounds[1:]):
        kind = KIND_SECTION if (end - start) >= _MIN_SECTION_CHARS else KIND_PROSE
        segments.extend(_emit(text, start, end, kind))

    for segment in segments:
        segment.start += offset
        segment.end += offset
    return segments


def split_segments(text: str, *, detect_code: bool = True, detect_sections: bool = True) -> List[Segment]:
    """Split document text into typed segments.

    Detection runs most-confident first: table markers (exact, emitted by the parser),
    then fenced code, then headings. Whatever is left is prose.

    Args:
        text: Full document text.
        detect_code: Isolate fenced code blocks.
        detect_sections: Split remaining prose on markdown headings.

    Returns:
        Segments in document order, each carrying offsets into ``text``.
    """
    if not text:
        return []

    segments: List[Segment] = []
    for segment in split_table_segments(text):
        if segment.kind == KIND_TABLE:
            segments.append(segment)
            continue

        stage: List[Segment] = [segment]

        if detect_code:
            expanded: List[Segment] = []
            for part in stage:
                expanded.extend(_split_code_segments(part.text, part.start))
            stage = expanded

        if detect_sections:
            expanded = []
            for part in stage:
                if part.kind == KIND_PROSE:
                    expanded.extend(_split_heading_segments(part.text, part.start))
                else:
                    expanded.append(part)
            stage = expanded

        segments.extend(stage)

    return [s for s in segments if s.text.strip()]


def segment_inventory(segments: List[Segment]) -> dict:
    """Summarise a segmentation, for logging and for deciding how to chunk.

    Returns counts and character shares per kind — the measured basis for choosing
    handlers, in place of guessing from filename or keyword heuristics.
    """
    counts: dict = {}
    chars: dict = {}
    for segment in segments:
        counts[segment.kind] = counts.get(segment.kind, 0) + 1
        chars[segment.kind] = chars.get(segment.kind, 0) + len(segment.text)
    total = sum(chars.values()) or 1
    return {
        "counts": counts,
        "chars": chars,
        "shares": {k: round(v / total, 3) for k, v in chars.items()},
        "total_chars": total,
    }
