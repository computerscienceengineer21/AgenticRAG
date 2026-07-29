from __future__ import annotations

import pytest

from packages.shared.link_intent import query_requests_links


@pytest.mark.parametrize(
    ("query", "expected"),
    [
        ("What benefits does the Sapphiro card offer?", False),
        ("Give me the link to apply for Sapphiro", True),
        ("What is the URL for the Sapphiro credit card?", True),
        ("Where can I apply online for Coral card?", True),
        ("Share the official page for ICICI credit cards", True),
        ("How do I apply for a credit card?", True),
    ],
)
def test_query_requests_links(query: str, expected: bool) -> None:
    assert query_requests_links(query) is expected
