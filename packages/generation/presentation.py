"""Structured blocks that let an answer be shown rather than only read.

Some answers are badly served by a paragraph. "Compare the three regions" wants a
table; "how did fees move over five years" wants a line; "what are the headline
numbers" wants a row of figures. This module defines those blocks and — far more
importantly — decides which of them are allowed to reach the user.

The design mirrors ``packages.core.step_details``: every block is a plain dict with a
``kind`` discriminator, so the UI renders all of them through one switch and adding a
block kind needs no frontend change.

The load-bearing part is :func:`verify_blocks`. A chart is a far more confident
presentation than a sentence, and a model transcribing figures out of a context
window will occasionally transcribe one that was never there. So a block survives
only if every number in it can be found in the evidence — or was computed by
``packages.numeric`` from figures that were. Everything else is dropped, and if all
blocks drop the answer falls back to prose. This is the same refusal the deep
research path already applies to derived values: it is better to say less than to
draw a confident picture of a number nobody wrote.
"""

from __future__ import annotations

import re
from typing import Any, Dict, Iterable, List, Optional, Sequence

import structlog

from packages.numeric.quantity import parse_quantity

logger = structlog.get_logger(__name__)

# Block kinds the renderer knows. A block of any other kind is dropped rather than
# passed through, because the UI would have nothing to do with it.
BLOCK_KINDS = frozenset(
    {"kpi", "bar", "line", "table", "comparison", "timeline", "callout"}
)

MAX_BLOCKS = 6
MAX_TABLE_ROWS = 50
MAX_TABLE_COLUMNS = 12
MAX_SERIES = 6
MAX_POINTS = 60

# Any run of digits, with optional separators and decimals. Deliberately greedy about
# what counts as a number: a figure the checker fails to notice is a figure that
# reaches the user unverified.
_NUMBER_RE = re.compile(r"[-+]?\(?\d[\d, '’]*(?:\.\d+)?\)?%?")

# A number with its currency prefix and scale suffix attached, so the parser is given
# "₹2.5 lakh" rather than the bare "2.5" — without the suffix the scale is lost and a
# chart plotting 250000 could not be matched to the document that wrote 2.5 lakh.
_QUANTITY_RE = re.compile(
    r"(?:(?:rs\.?|inr|usd|eur|gbp|aed)\s*)?[₹$€£¥]?\s*"
    r"[-+]?\(?\d[\d, '’]*(?:\.\d+)?\)?\s*"
    r"(?:%|percent|crore|lakh|lakhs|million|billion|trillion|thousand|bn|mn|k)?",
    re.IGNORECASE,
)

# Counts, ranks and list positions. Requiring evidence for these rejects correct
# blocks constantly — an axis labelled 1..10 is not a factual claim.
_TRIVIAL_MAX = 100

# Four-digit values in this range are almost always years, which a block legitimately
# introduces (an axis label, a period heading) without the corpus stating them.
_YEAR_RANGE = range(1900, 2101)


def _clean_number(text: str) -> str:
    """Strip separators and accounting parentheses so two spellings compare equal."""
    stripped = text.strip().strip("%")
    negative = stripped.startswith("(") and stripped.endswith(")")
    stripped = stripped.strip("()")
    stripped = re.sub(r"[, '’]", "", stripped)
    return f"-{stripped}" if negative else stripped


def _numeric_tokens(text: Any) -> List[str]:
    """Every number appearing in a value, normalised for comparison."""
    if text is None:
        return []
    return [_clean_number(match) for match in _NUMBER_RE.findall(str(text))]


def _is_trivial(token: str) -> bool:
    """Whether a number is too ordinary to demand evidence for.

    Kept deliberately narrow. An earlier, looser rule treated anything up to a few
    thousand as trivial, which waved through exactly the kind of mid-sized figure a
    business answer is actually about.
    """
    try:
        value = abs(float(token))
    except ValueError:
        return True
    if value != int(value):
        return False
    if int(value) in _YEAR_RANGE:
        return True
    return value <= _TRIVIAL_MAX


def _block_numbers(block: Dict[str, Any]) -> List[str]:
    """Collect every number a block would put on screen.

    Titles and labels are included: "Revenue up 41%" is a claim whether it sits in a
    heading or a cell.
    """
    numbers: List[str] = []

    for key in ("title", "label", "value", "delta", "x_label", "y_label", "text"):
        numbers.extend(_numeric_tokens(block.get(key)))

    for row in block.get("rows") or []:
        for cell in row or []:
            numbers.extend(_numeric_tokens(cell))

    for series in block.get("series") or []:
        if not isinstance(series, dict):
            continue
        for point in series.get("points") or []:
            if isinstance(point, dict):
                numbers.extend(_numeric_tokens(point.get("y")))

    for event in block.get("events") or []:
        if isinstance(event, dict):
            numbers.extend(_numeric_tokens(event.get("label")))

    for item in block.get("items") or []:
        if isinstance(item, dict):
            for value in (item.get("attributes") or {}).values():
                numbers.extend(_numeric_tokens(value))

    return numbers


def evidence_numbers(texts: Iterable[str]) -> set[str]:
    """Every number the evidence contains, in comparable form.

    Both the literal spelling and the parsed value are recorded, so ``"₹2.5 lakh"``
    in a document matches ``250000`` in a block and vice versa.
    """
    found: set[str] = set()
    for text in texts:
        if not text:
            continue
        for span in _QUANTITY_RE.findall(str(text)):
            span = span.strip()
            if not span:
                continue
            for token in _NUMBER_RE.findall(span):
                found.add(_clean_number(token))
            # Parsed from the full span so the scale word survives: this is what
            # lets "₹2.5 lakh" in a document support "250000" in a chart.
            quantity = parse_quantity(span)
            if quantity is not None:
                found.add(_normalize_decimal(quantity.value))
                found.add(_normalize_decimal(quantity.base_value()))
    return found


def _normalize_decimal(value: Any) -> str:
    """Render a Decimal without exponent or trailing zeros, for set comparison."""
    try:
        as_float = float(value)
    except (TypeError, ValueError):
        return str(value)
    if as_float == int(as_float):
        return str(int(as_float))
    return repr(as_float)


def _supported(token: str, known: set[str]) -> bool:
    """Whether one number from a block can be traced to the evidence."""
    if token in known:
        return True
    # A document writing "1077.68" supports a block writing "1077.7" only if the
    # value survives a float comparison — string equality is too brittle for the
    # rounding a model does when it copies.
    try:
        value = float(token)
    except ValueError:
        return False
    for candidate in known:
        try:
            if abs(float(candidate) - value) < 1e-6:
                return True
        except ValueError:
            continue
    return False


def verify_blocks(
    blocks: Sequence[Dict[str, Any]],
    *,
    evidence_texts: Iterable[str],
    trusted_blocks: Sequence[Dict[str, Any]] = (),
) -> tuple[List[Dict[str, Any]], List[Dict[str, str]]]:
    """Keep only the blocks whose numbers the evidence supports.

    Args:
        blocks: Candidate blocks, typically written by the model.
        evidence_texts: The chunk texts the answer was built from.
        trusted_blocks: Blocks built in Python from a computed result set. These
            skip verification because their numbers came out of the query engine,
            not out of a context window — checking them against prose would reject
            every correctly computed total.

    Returns:
        ``(kept, dropped)`` where each dropped entry records the block's title and
        why it went, so the Execution Inspector can show what was withheld. A
        dropped block is not an error; it is the system declining to draw a picture
        it cannot source.
    """
    known = evidence_numbers(evidence_texts)
    kept: List[Dict[str, Any]] = list(trusted_blocks)
    dropped: List[Dict[str, str]] = []

    for block in blocks:
        if not isinstance(block, dict):
            continue
        kind = str(block.get("kind") or "")
        title = str(block.get("title") or block.get("label") or kind or "block")

        if kind not in BLOCK_KINDS:
            dropped.append({"title": title, "reason": f"unknown block kind '{kind}'"})
            continue

        unsupported = [
            token
            for token in _block_numbers(block)
            if not _is_trivial(token) and not _supported(token, known)
        ]
        if unsupported:
            dropped.append(
                {
                    "title": title,
                    "reason": (
                        "these figures appear in no source: "
                        + ", ".join(sorted(set(unsupported))[:5])
                    ),
                }
            )
            continue

        kept.append(block)

    if dropped:
        logger.info(
            "presentation_blocks_dropped",
            kept=len(kept),
            dropped=len(dropped),
            reasons=[entry["reason"] for entry in dropped],
        )

    return kept[:MAX_BLOCKS], dropped


# ---------------------------------------------------------------------------
# Building blocks from a computed result set
# ---------------------------------------------------------------------------


def blocks_from_table_result(
    columns: Sequence[str],
    rows: Sequence[Sequence[Any]],
    *,
    title: str = "",
    prefer_chart: bool = True,
) -> List[Dict[str, Any]]:
    """Build blocks directly from a table query's result set.

    Numbers here are never retyped by a model — they are the engine's own output —
    which is why the blocks this produces are passed to :func:`verify_blocks` as
    trusted. This is the difference between a chart that is merely plausible and one
    that is exactly the query's answer.

    A two-column result whose second column is numeric also yields a bar chart,
    because that shape ("label, measure") is what a comparison or breakdown question
    returns and is the one case where a chart genuinely beats the table.
    """
    if not columns or not rows:
        return []

    trimmed = [list(row)[:MAX_TABLE_COLUMNS] for row in rows[:MAX_TABLE_ROWS]]
    blocks: List[Dict[str, Any]] = [
        {
            "kind": "table",
            "title": title or "Computed result",
            "columns": [str(column) for column in columns[:MAX_TABLE_COLUMNS]],
            "rows": [["" if cell is None else str(cell) for cell in row] for row in trimmed],
        }
    ]

    if prefer_chart and len(columns) == 2 and 1 < len(trimmed) <= MAX_POINTS:
        points = []
        for row in trimmed:
            if len(row) < 2:
                continue
            quantity = parse_quantity(str(row[1]))
            if quantity is None:
                points = []
                break
            points.append({"x": str(row[0]), "y": float(quantity.value)})
        if points:
            blocks.append(
                {
                    "kind": "bar",
                    "title": title or "Computed result",
                    "x_label": str(columns[0]),
                    "y_label": str(columns[1]),
                    "series": [{"name": str(columns[1]), "points": points}],
                }
            )

    return blocks


def normalize_blocks(raw: Any, limit: int = MAX_BLOCKS) -> List[Dict[str, Any]]:
    """Coerce whatever the model returned into a list of block dicts.

    Shape errors lose the offending block, never the whole presentation.
    """
    if not isinstance(raw, list):
        return []

    blocks: List[Dict[str, Any]] = []
    for entry in raw[:limit]:
        if not isinstance(entry, dict):
            continue
        kind = str(entry.get("kind") or "").strip().lower()
        if kind not in BLOCK_KINDS:
            continue
        block: Dict[str, Any] = {"kind": kind, "title": str(entry.get("title") or "")}
        for key in ("label", "value", "delta", "x_label", "y_label", "text", "tone"):
            if entry.get(key) is not None:
                block[key] = str(entry[key])
        if isinstance(entry.get("columns"), list):
            block["columns"] = [str(c) for c in entry["columns"][:MAX_TABLE_COLUMNS]]
        if isinstance(entry.get("rows"), list):
            block["rows"] = [
                ["" if cell is None else str(cell) for cell in row[:MAX_TABLE_COLUMNS]]
                for row in entry["rows"][:MAX_TABLE_ROWS]
                if isinstance(row, list)
            ]
        series = _normalize_series(entry.get("series"))
        if series:
            block["series"] = series
        events = _normalize_events(entry.get("events"))
        if events:
            block["events"] = events
        items = _normalize_items(entry.get("items"))
        if items:
            block["items"] = items
        if isinstance(entry.get("source_chunk_ids"), list):
            block["source_chunk_ids"] = [str(i) for i in entry["source_chunk_ids"][:10]]
        blocks.append(block)
    return blocks


def _normalize_series(raw: Any) -> List[Dict[str, Any]]:
    if not isinstance(raw, list):
        return []
    series: List[Dict[str, Any]] = []
    for entry in raw[:MAX_SERIES]:
        if not isinstance(entry, dict):
            continue
        points = []
        for point in (entry.get("points") or [])[:MAX_POINTS]:
            if not isinstance(point, dict) or point.get("y") is None:
                continue
            try:
                points.append({"x": str(point.get("x", "")), "y": float(point["y"])})
            except (TypeError, ValueError):
                continue
        if points:
            series.append({"name": str(entry.get("name") or ""), "points": points})
    return series


def _normalize_events(raw: Any) -> List[Dict[str, str]]:
    if not isinstance(raw, list):
        return []
    return [
        {"date": str(entry.get("date", "")), "label": str(entry.get("label", ""))}
        for entry in raw[:MAX_POINTS]
        if isinstance(entry, dict) and entry.get("label")
    ]


def _normalize_items(raw: Any) -> List[Dict[str, Any]]:
    if not isinstance(raw, list):
        return []
    items: List[Dict[str, Any]] = []
    for entry in raw[:MAX_TABLE_ROWS]:
        if not isinstance(entry, dict) or not entry.get("label"):
            continue
        attributes = entry.get("attributes")
        items.append(
            {
                "label": str(entry["label"]),
                "attributes": (
                    {str(k): str(v) for k, v in attributes.items()}
                    if isinstance(attributes, dict)
                    else {}
                ),
            }
        )
    return items
