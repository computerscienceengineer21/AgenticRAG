"""Detect when a user query is asking for URLs or clickable links."""

from __future__ import annotations

import re

_LINK_INTENT_PATTERN = re.compile(
    r"\b("
    r"link|links|url|urls|hyperlink|hyperlinks|website|webpage|web page|"
    r"apply online|where can i apply|how (?:do i|to) apply|where to apply|"
    r"click here|visit|go to|open page|source page|redirect|"
    r"share the link|give me the link|what(?:'s| is) the link|"
    r"application link|apply link|official page|official site"
    r")\b",
    re.IGNORECASE,
)


def query_requests_links(query: str | None) -> bool:
    """Return True when the user explicitly asks for links or URLs."""
    text = (query or "").strip()
    if not text:
        return False
    return bool(_LINK_INTENT_PATTERN.search(text))
