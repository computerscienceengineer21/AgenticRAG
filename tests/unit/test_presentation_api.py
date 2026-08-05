"""Tests for carrying verified presentation blocks onto the query response."""

from __future__ import annotations

from apps.api.routes.query import _build_query_response, _parse_presentation
from packages.shared.types import GenerationResult


def _response(metadata: dict):
    return _build_query_response(
        query_id="q",
        request_id="r",
        response_id="rs",
        generation_result=GenerationResult(
            text="Fee revenue rose.", citations=["c1"], metadata=metadata
        ),
    )


def test_blocks_reach_the_response():
    response = _response(
        {
            "presentation": {
                "layout": "trend",
                "blocks": [
                    {
                        "kind": "line",
                        "title": "Fees",
                        "series": [
                            {"name": "crore", "points": [{"x": "FY24", "y": 902.1}]}
                        ],
                    }
                ],
            }
        }
    )

    assert response.presentation is not None
    assert response.presentation.layout == "trend"
    assert response.presentation.blocks[0].series[0].points[0].y == 902.1


def test_an_ordinary_answer_carries_no_presentation():
    assert _response({"confidence": "high"}).presentation is None


def test_a_malformed_block_costs_only_itself():
    """The answer text is already complete; a bad block must not 500 the request."""
    presentation = _parse_presentation(
        {
            "layout": "kpi_row",
            "blocks": [
                {"kind": "kpi", "label": "Fees", "value": "1,077.68"},
                {"kind": "not-a-kind", "title": "?"},
                "not even a dict",
            ],
        }
    )

    assert presentation is not None
    assert [block.kind for block in presentation.blocks] == ["kpi"]


def test_a_presentation_with_no_valid_blocks_is_omitted():
    assert _parse_presentation({"layout": "trend", "blocks": []}) is None
    assert _parse_presentation({"blocks": [{"kind": "wormhole"}]}) is None


def test_a_non_dict_payload_is_ignored():
    assert _parse_presentation(None) is None
    assert _parse_presentation("blocks") is None


def test_the_layout_defaults_to_prose():
    presentation = _parse_presentation(
        {"blocks": [{"kind": "callout", "text": "note"}]}
    )

    assert presentation is not None
    assert presentation.layout == "prose"
