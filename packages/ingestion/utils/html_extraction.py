"""HTML extraction helpers for ingestion.

Strips navigation/scripts, extracts main content, and emits markdown-like text
with heading structure and clickable link URLs suitable for retrieval/citations.
"""

from __future__ import annotations

import html as html_module
import json
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
from urllib.parse import urljoin, urlparse

from packages.ingestion.utils.table_format import table_to_markdown, wrap_table_block
from packages.ingestion.utils.text_preservation import detect_encoding_and_read, preserve_parsed_text

_REMOVAL_TAGS = frozenset(
    {
        "script",
        "style",
        "noscript",
        "svg",
        "iframe",
        "template",
        "link",
        "meta",
    }
)

_NOISE_CLASS_SUBSTRINGS = (
    "megamenu",
    "skip-to-main",
    "cookie",
    "clientlib",
    "prehiding",
    "sr-only",
    "nav__banner",
    "sublevel",
    "v-line",
    "back__btn",
)

_MAIN_CONTENT_SELECTORS = (
    "main",
    "[role='main']",
    "#main-content",
    ".main-content",
    "article.hero-widget",
    ".hero-widget-wrapper",
    ".aem-GridColumn",
)

_MARKDOWN_LINK_RE = re.compile(r"\[([^\]]+)\]\(([^)]+)\)")


def _class_attr(tag: Any) -> str:
    classes = tag.get("class") or []
    if isinstance(classes, str):
        return classes.lower()
    return " ".join(str(c) for c in classes).lower()


def _is_noise_element(tag: Any) -> bool:
    if getattr(tag, "name", None) in {"nav", "header", "footer"}:
        return True
    class_text = _class_attr(tag)
    tag_id = str(tag.get("id") or "").lower()
    haystack = f"{class_text} {tag_id}"
    return any(pattern in haystack for pattern in _NOISE_CLASS_SUBSTRINGS)


def _strip_html_tags(text: str) -> str:
    cleaned = re.sub(r"<[^>]+>", " ", text or "")
    cleaned = html_module.unescape(cleaned)
    return re.sub(r"\s+", " ", cleaned).strip()


def _extract_canonical_url(soup: Any) -> Optional[str]:
    for link in soup.find_all("link", rel=True):
        rel = link.get("rel")
        if isinstance(rel, list):
            rel_values = [str(item).lower() for item in rel]
        else:
            rel_values = [str(rel).lower()]
        if "canonical" not in rel_values:
            continue
        href = str(link.get("href") or "").strip()
        if href:
            return _normalize_href(href, base_url=None)
    return None


def _normalize_href(href: Optional[str], *, base_url: Optional[str]) -> Optional[str]:
    raw = html_module.unescape(str(href or "").strip())
    if not raw or raw.startswith("#"):
        return None
    lowered = raw.lower()
    if lowered.startswith(("javascript:", "mailto:", "tel:", "data:")):
        return None

    if base_url and not urlparse(raw).scheme:
        raw = urljoin(base_url, raw)

    parsed = urlparse(raw)
    if parsed.scheme not in {"http", "https"}:
        return None
    return raw


def extract_links_from_markdown(text: str) -> List[Dict[str, str]]:
    """Return deduplicated markdown links as ``{text, href}`` records."""
    links: List[Dict[str, str]] = []
    seen: set[str] = set()
    for match in _MARKDOWN_LINK_RE.finditer(text or ""):
        label = match.group(1).strip()
        href = match.group(2).strip()
        if not label or not href or href in seen:
            continue
        seen.add(href)
        links.append({"text": label, "href": href})
    return links


def _extract_card_json_sections(soup: Any, *, base_url: Optional[str]) -> List[str]:
    """Pull structured product/card copy embedded in JSON script blocks."""
    sections: List[str] = []
    seen: set[str] = set()

    for script in soup.find_all("script", attrs={"type": "application/json"}):
        raw = (script.string or script.get_text() or "").strip()
        if not raw:
            continue
        try:
            payload = json.loads(raw)
        except json.JSONDecodeError:
            continue
        if not isinstance(payload, dict):
            continue

        title = _strip_html_tags(str(payload.get("title") or ""))
        if not title:
            continue

        subheading = _strip_html_tags(str(payload.get("cardSubheading") or payload.get("cardLabel") or ""))
        paragraph = _strip_html_tags(str(payload.get("cardParagraph") or ""))
        pointers = str(payload.get("pointers") or "").replace("||", " | ").strip()
        strip_text = _strip_html_tags(str(payload.get("cardTopStrip") or ""))

        detail_href = _normalize_href(
            str(payload.get("detailsLink") or payload.get("cardPagePath") or ""),
            base_url=base_url,
        )
        apply_href = _normalize_href(str(payload.get("applyLink") or ""), base_url=base_url)

        lines = [f"### {title}"]
        if strip_text:
            lines.append(f"Tag: {strip_text}")
        if subheading:
            lines.append(subheading)
        if paragraph:
            lines.append(paragraph)
        if pointers:
            lines.append(f"Benefits: {pointers}")
        if detail_href:
            lines.append(f"[View details]({detail_href})")
        if apply_href:
            lines.append(f"[Apply / check eligibility]({apply_href})")

        block = "\n".join(line for line in lines if line.strip())
        if block and block not in seen:
            seen.add(block)
            sections.append(block)

    return sections


def _find_content_root(soup: Any) -> Any:
    for selector in _MAIN_CONTENT_SELECTORS:
        node = soup.select_one(selector)
        if node is not None and node.get_text(" ", strip=True):
            return node
    body = soup.body
    return body if body is not None else soup


def _normalize_inline_text(text: str) -> str:
    text = html_module.unescape(text or "")
    text = text.replace("\xa0", " ")
    text = re.sub(r"[ \t]+", " ", text)
    return text.strip()


def _render_html_table(tag: Any) -> Optional[str]:
    """Render a ``<table>`` as a markdown grid, or None if it is not a data grid.

    Nested tables and single-cell tables are usually page layout rather than data,
    and rendering those as grids would invent structure. Only a table with at least
    two rows and two columns is treated as data.
    """
    if tag.find("table") is not None:  # outer element of a nested layout
        return None

    rows: List[List[str]] = []
    for tr in tag.find_all("tr"):
        cells = tr.find_all(["th", "td"])
        if not cells:
            continue
        rows.append([_normalize_inline_text(c.get_text(" ", strip=True)) for c in cells])

    if len(rows) < 2 or max((len(r) for r in rows), default=0) < 2:
        return None

    caption_el = tag.find("caption")
    caption = (
        _normalize_inline_text(caption_el.get_text(" ", strip=True))
        if caption_el is not None
        else None
    )
    markdown = table_to_markdown(rows, caption=caption)
    return wrap_table_block(markdown) if markdown else None


def _element_to_markdown(
    tag: Any,
    *,
    heading_path: List[str],
    lines: List[str],
    base_url: Optional[str],
) -> None:
    name = getattr(tag, "name", None)
    if not name:
        return

    if name in _REMOVAL_TAGS:
        return

    if _is_noise_element(tag):
        return

    if name == "a":
        href = _normalize_href(tag.get("href"), base_url=base_url)
        text = _normalize_inline_text(tag.get_text(" ", strip=True))
        if href and text:
            lines.append(f"[{text}]({href})")
        elif text:
            lines.append(text)
        lines.append("")
        return

    if name in {"h1", "h2", "h3", "h4", "h5", "h6"}:
        level = int(name[1])
        text = _normalize_inline_text(tag.get_text(" ", strip=True))
        if text:
            lines.append(f"{'#' * level} {text}")
            lines.append("")
        return

    if name == "table":
        # Must be handled before the container pass-through below: recursing into
        # a table sends each <tr> to the generic branch, which emits the whole row
        # as space-joined text and detaches every value from its column heading.
        markdown = _render_html_table(tag)
        if markdown:
            lines.append(markdown)
            lines.append("")
            return
        # Not a real data grid (a layout table, or a single cell) — fall through
        # and treat it as an ordinary container.
        for child in list(tag.children):
            if getattr(child, "name", None):
                _element_to_markdown(
                    child, heading_path=heading_path, lines=lines, base_url=base_url
                )
        return

    if name in {"p", "li", "td", "th", "dd", "dt", "blockquote", "figcaption"}:
        text = _normalize_inline_text(tag.get_text(" ", strip=True))
        if text:
            prefix = "- " if name == "li" else ""
            lines.append(f"{prefix}{text}")
            lines.append("")
        return

    # `details`/`summary` are accordion wrappers. Without them here, the catch-all
    # below flattens the whole subtree with get_text() and never recurses — which
    # is how tables inside collapsible FAQ sections lost their structure.
    if name in {
        "ul",
        "ol",
        "section",
        "article",
        "div",
        "span",
        "main",
        "body",
        "details",
        "summary",
        "figure",
    }:
        for child in list(tag.children):
            if getattr(child, "name", None):
                _element_to_markdown(child, heading_path=heading_path, lines=lines, base_url=base_url)
        return

    text = _normalize_inline_text(tag.get_text(" ", strip=True))
    if text and name not in {"html", "head", "body"}:
        lines.append(text)
        lines.append("")


def _collapse_blank_lines(text: str) -> str:
    lines = [line.rstrip() for line in text.splitlines()]
    collapsed: List[str] = []
    blank = False
    for line in lines:
        if not line.strip():
            if not blank:
                collapsed.append("")
            blank = True
            continue
        collapsed.append(line)
        blank = False
    return "\n".join(collapsed).strip()


def extract_html_to_markdown(path: Path) -> Tuple[str, Dict[str, Any]]:
    """Extract readable markdown-like text from an HTML file."""
    try:
        from bs4 import BeautifulSoup
    except ImportError as exc:  # pragma: no cover - dependency guard
        raise ImportError(
            "beautifulsoup4 is required for HTML parsing. Install with: pip install beautifulsoup4"
        ) from exc

    raw_html, encoding_used = detect_encoding_and_read(path)
    soup = BeautifulSoup(raw_html, "html.parser")

    page_title = _normalize_inline_text(soup.title.get_text(" ", strip=True) if soup.title else "")
    canonical_url = _extract_canonical_url(soup)
    card_sections = _extract_card_json_sections(soup, base_url=canonical_url)

    for tag_name in _REMOVAL_TAGS:
        for tag in soup.find_all(tag_name):
            tag.decompose()

    for tag in soup.find_all(_is_noise_element):
        tag.decompose()

    content_root = _find_content_root(soup)
    lines: List[str] = []
    if page_title:
        lines.extend([f"# {page_title}", ""])
    if canonical_url:
        lines.append(f"[View original page]({canonical_url})")
        lines.append("")

    _element_to_markdown(content_root, heading_path=[], lines=lines, base_url=canonical_url)

    if card_sections:
        lines.extend(["## Credit card products", ""])
        lines.extend(section + "\n" for section in card_sections)

    markdown = _collapse_blank_lines("\n".join(lines))
    page_links = extract_links_from_markdown(markdown)
    metadata: Dict[str, Any] = {
        "library": "html_extraction",
        "encoding_used": encoding_used,
        "page_title": page_title,
        "canonical_url": canonical_url,
        "page_url": canonical_url,
        "num_card_sections": len(card_sections),
        "content_chars": len(markdown),
        "page_links": page_links[:50],
    }
    return preserve_parsed_text(markdown), metadata


def split_markdown_sections(markdown: str) -> List[Tuple[str, str]]:
    """Split markdown into (heading_path, section_body) pairs."""
    sections: List[Tuple[str, str]] = []
    heading_stack: List[Tuple[int, str]] = []
    current_lines: List[str] = []
    current_path = ""

    def flush() -> None:
        nonlocal current_lines, current_path
        body = "\n".join(current_lines).strip()
        if body:
            sections.append((current_path, body))
        current_lines = []

    for line in markdown.splitlines():
        heading_match = re.match(r"^(#{1,6})\s+(.+)$", line.strip())
        if heading_match:
            flush()
            level = len(heading_match.group(1))
            title = heading_match.group(2).strip()
            heading_stack = [(lvl, text) for lvl, text in heading_stack if lvl < level]
            heading_stack.append((level, title))
            current_path = " > ".join(text for _, text in heading_stack)
            current_lines = [line.strip()]
            continue
        current_lines.append(line)

    flush()
    return sections


def primary_source_url(
    *,
    canonical_url: Optional[str],
    links: List[Dict[str, str]],
) -> Optional[str]:
    """Pick the best page URL for a chunk citation."""
    for link in links:
        href = str(link.get("href") or "").strip()
        text = str(link.get("text") or "").lower()
        if not href:
            continue
        if "view details" in text or "view original page" in text:
            return href
    if links:
        return str(links[0].get("href") or "") or canonical_url
    return canonical_url
