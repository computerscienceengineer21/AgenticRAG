"""Tests for the per-step detail payload behind the Execution Inspector."""

from __future__ import annotations

from packages.core.context import ExecutionContext
from packages.core.step_details import (
    MAX_CHUNKS,
    MAX_TABLE_ROWS,
    MAX_TEXT_CHARS,
    chunks_section,
    code_section,
    collected_step_details,
    has_step_detail,
    kv_section,
    record_step_detail,
    set_current_step,
    table_section,
    text_section,
)


def _context(capture: bool = True) -> ExecutionContext:
    context = ExecutionContext()
    context.metadata["capture_step_details"] = capture
    return context


# ---------------------------------------------------------------------------
# Recorder
# ---------------------------------------------------------------------------


def test_recording_is_a_no_op_when_capture_is_off():
    """Prompts and result sets must not ride along on a production response."""
    context = _context(capture=False)

    record_step_detail(context, step_id="s1", sections=[text_section("Prompt", "secret")])

    assert collected_step_details(context) == []


def test_recording_is_a_no_op_without_a_context():
    record_step_detail(None, step_id="s1", sections=[text_section("Prompt", "hi")])  # no raise


def test_recording_without_a_step_id_is_dropped():
    """An unqualified record outside a plan step has no row to attach to."""
    context = _context()

    record_step_detail(context, sections=[text_section("Prompt", "hi")])

    assert collected_step_details(context) == []


def test_current_step_supplies_the_id_for_unqualified_records():
    context = _context()
    set_current_step(context, "plan-step-1")

    record_step_detail(context, sections=[text_section("Prompt", "hi")])

    details = collected_step_details(context)
    assert [entry["step_id"] for entry in details] == ["plan-step-1"]

    set_current_step(context, None)
    record_step_detail(context, sections=[text_section("Later", "ignored")])
    assert len(collected_step_details(context)[0]["sections"]) == 1


def test_records_for_the_same_step_merge():
    """The agent and the orchestrator each describe part of the same row."""
    context = _context()

    record_step_detail(
        context,
        step_id="table-query",
        agent_name="TableQueryAgent",
        label="Table query",
        sections=[text_section("SQL prompt", "schema...")],
    )
    record_step_detail(
        context,
        step_id="table-query",
        agent_name="Other",
        label="Other",
        sections=[code_section("SQL fired", "SELECT 1")],
    )

    details = collected_step_details(context)
    assert len(details) == 1
    assert [section["title"] for section in details[0]["sections"]] == [
        "SQL prompt",
        "SQL fired",
    ]
    # The first namer wins so a merge cannot rename the row.
    assert details[0]["agent_name"] == "TableQueryAgent"
    assert details[0]["label"] == "Table query"


def test_has_step_detail_reports_what_was_recorded():
    context = _context()
    assert has_step_detail(context, "s1") is False

    record_step_detail(context, step_id="s1", sections=[text_section("A", "b")])

    assert has_step_detail(context, "s1") is True
    assert has_step_detail(context, "s2") is False


def test_empty_sections_are_dropped():
    """Builders return None for absent values so callers can inline them."""
    context = _context()

    record_step_detail(
        context,
        step_id="s1",
        sections=[text_section("Error", None), text_section("Answer", "  "), text_section("Q", "x")],
    )

    assert [section["title"] for section in collected_step_details(context)[0]["sections"]] == ["Q"]


# ---------------------------------------------------------------------------
# Section builders
# ---------------------------------------------------------------------------


def test_text_section_truncates_and_flags():
    section = text_section("Prompt", "x" * (MAX_TEXT_CHARS + 10))

    assert len(section["content"]) == MAX_TEXT_CHARS
    assert section["truncated"] is True


def test_code_section_carries_a_language():
    section = code_section("SQL", "SELECT 1")

    assert section["kind"] == "code"
    assert section["language"] == "sql"
    assert section["truncated"] is False


def test_kv_section_drops_empty_values_and_renders_scalars():
    section = kv_section(
        "Model",
        {"Model": "gemma", "Missing": None, "Blank": "", "Empty list": [], "Grounded": True},
    )

    assert section["items"] == [
        {"label": "Model", "value": "gemma"},
        {"label": "Grounded", "value": "yes"},
    ]


def test_kv_section_is_none_when_nothing_survives():
    assert kv_section("Model", {"a": None, "b": ""}) is None


def test_table_section_caps_rows_and_keeps_the_true_count():
    rows = [[index, f"row-{index}"] for index in range(MAX_TABLE_ROWS + 5)]

    section = table_section("Rows", ["n", "name"], rows)

    assert section["columns"] == ["n", "name"]
    assert len(section["rows"]) == MAX_TABLE_ROWS
    assert section["row_count"] == MAX_TABLE_ROWS + 5
    assert section["truncated"] is True
    # Cells are stringified so the payload stays JSON-safe.
    assert section["rows"][0] == ["0", "row-0"]


def test_table_section_renders_nulls_as_blanks():
    section = table_section("Rows", ["a"], [[None]])

    assert section["rows"] == [[""]]


def test_table_section_is_none_when_there_is_nothing_to_show():
    assert table_section("Rows", None, None) is None


def test_chunks_section_caps_and_pairs_scores():
    chunks = [{"id": f"c{index}", "content": "text"} for index in range(MAX_CHUNKS + 3)]
    scores = [0.9] * len(chunks)

    section = chunks_section("Retrieved", chunks, scores)

    assert len(section["chunks"]) == MAX_CHUNKS
    assert section["total"] == MAX_CHUNKS + 3
    assert section["truncated"] is True
    assert section["chunks"][0]["score"] == 0.9


def test_chunks_section_reads_chunk_objects():
    from packages.shared.types import Chunk

    section = chunks_section(
        "Retrieved",
        [Chunk(id="c1", content="body", document_id="d1", chunk_index=0, metadata={"page_start": 3})],
    )

    assert section["chunks"][0]["id"] == "c1"
    assert section["chunks"][0]["document_id"] == "d1"
    assert section["chunks"][0]["page_start"] == 3
    assert section["chunks"][0]["score"] is None


def test_chunks_section_is_none_without_chunks():
    assert chunks_section("Retrieved", []) is None


def test_table_section_with_an_empty_note_still_renders_a_block():
    """A failed step's result block must not vanish — "no rows, and here is why"
    is the most useful thing it can say."""
    section = table_section("Rows returned", [], [], empty_note="The query failed.")

    assert section["kind"] == "table"
    assert section["rows"] == []
    assert section["empty_note"] == "The query failed."


def test_table_section_without_a_note_still_returns_none_when_empty():
    assert table_section("Rows returned", [], []) is None


def test_a_bound_query_that_matched_nothing_keeps_its_columns_and_the_note():
    """Columns without rows is a real outcome, distinct from a failure."""
    section = table_section("Rows returned", ["a", "b"], [], empty_note="No rows matched.")

    assert section["columns"] == ["a", "b"]
    assert section["empty_note"] == "No rows matched."


def test_a_populated_table_carries_no_empty_note():
    section = table_section("Rows", ["a"], [["1"]], empty_note="unused")

    assert section["empty_note"] is None


def test_current_step_id_reports_the_running_plan_step():
    """Agents that emit their own timeline row read this so they join the
    orchestrator's row instead of creating a second one."""
    from packages.core.step_details import current_step_id

    context = _context()
    assert current_step_id(context) is None
    assert current_step_id(None) is None

    set_current_step(context, "plan-step-3")
    assert current_step_id(context) == "plan-step-3"

    set_current_step(context, None)
    assert current_step_id(context) is None
