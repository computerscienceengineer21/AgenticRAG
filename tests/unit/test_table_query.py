"""Table query engine, SQL guard, artifacts and agent.

The guard tests are a security boundary, not a formatting check: the statement
being validated was written by an LLM from an untrusted question. Do not relax an
assertion here to make a query work — widen the prompt instead.
"""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any, List

import pytest

from packages.core.context import ExecutionContext
from packages.shared.types import AgentInput, Chunk
from packages.table_query.artifacts import (
    build_frame,
    parse_markdown_grid,
    schema_description,
    write_artifact,
)
from packages.table_query.catalog import SCHEMA_CONTENT_TYPE, find_queryable_tables
from packages.table_query.engine import (
    RELATION_NAME,
    result_to_markdown,
    run_table_query,
)
from packages.table_query.sql_guard import SqlNotAllowed, validate_sql


# ---------------------------------------------------------------------------
# SQL guard — security boundary
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "sql",
    [
        "SELECT * FROM tbl",
        "select a, b from tbl where a > 1",
        "SELECT AVG(rate) FROM tbl",
        "SELECT city FROM tbl ORDER BY fee DESC LIMIT 1",
        "WITH x AS (SELECT * FROM tbl) SELECT MAX(a) FROM x",
        "SELECT * FROM tbl -- a trailing comment",
        "SELECT * FROM tbl;",
        "```sql\nSELECT * FROM tbl\n```",
    ],
)
def test_read_only_queries_are_allowed(sql: str):
    assert validate_sql(sql, relation="tbl").sql


@pytest.mark.parametrize(
    "sql,reason",
    [
        ("SELECT 1 FROM tbl; DROP TABLE tbl", "second statement"),
        ("DROP TABLE tbl", "ddl"),
        ("DELETE FROM tbl", "dml"),
        ("UPDATE tbl SET a = 1", "dml"),
        ("INSERT INTO tbl VALUES (1)", "dml"),
        ("CREATE TABLE evil AS SELECT * FROM tbl", "ddl"),
        ("ATTACH '/tmp/x.db' AS x", "attach"),
        ("COPY tbl TO '/tmp/leak.csv'", "exfiltration"),
        ("INSTALL httpfs", "extension"),
        ("LOAD httpfs", "extension"),
        ("PRAGMA database_list", "introspection"),
        ("SELECT * FROM read_csv('/etc/passwd')", "local file read"),
        ("SELECT * FROM read_parquet('/etc/hosts')", "local file read"),
        ("SELECT * FROM glob('/**')", "filesystem walk"),
        ("SELECT * FROM other_table", "unregistered relation"),
        ("", "empty"),
        ("   ", "blank"),
    ],
)
def test_dangerous_or_invalid_sql_is_rejected(sql: str, reason: str):
    with pytest.raises(SqlNotAllowed):
        validate_sql(sql, relation="tbl")


def test_a_keyword_inside_a_string_literal_does_not_trip_the_guard():
    """A fee description may legitimately contain the word "update"."""
    sql = "SELECT * FROM tbl WHERE note = 'pending update of charges'"
    assert validate_sql(sql, relation="tbl").sql


def test_a_keyword_hidden_in_a_comment_does_not_evade_single_statement_check():
    """`--` makes the rest inert, so this is genuinely one SELECT and is allowed."""
    assert validate_sql("SELECT 1 FROM tbl -- ; DROP TABLE tbl", relation="tbl").sql


def test_the_trailing_semicolon_trick_is_caught():
    with pytest.raises(SqlNotAllowed, match="single SQL statement"):
        validate_sql("SELECT 1 FROM tbl;;SELECT 2 FROM tbl", relation="tbl")


# ---------------------------------------------------------------------------
# Engine
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def fees_artifact(tmp_path_factory) -> str:
    import pandas as pd

    directory = tmp_path_factory.mktemp("tables")
    path = directory / "fees.parquet"
    pd.DataFrame(
        {
            "city": ["Mumbai", "Delhi", "Pune", "Mumbai"],
            "fee": [250.0, 150.0, 600.0, 300.0],
            "fee_raw": ["Rs 250", "Rs 150", "Rs 600", "Rs 300"],
        }
    ).to_parquet(path, index=False)
    return str(path)


def test_aggregate_query_returns_a_computed_value(fees_artifact: str):
    """The class of question retrieval cannot answer at all."""
    result = run_table_query(fees_artifact, "SELECT AVG(fee) AS avg_fee FROM tbl")
    assert result.ok
    assert result.rows[0][0] == pytest.approx(325.0)


def test_superlative_query(fees_artifact: str):
    result = run_table_query(
        fees_artifact, "SELECT city FROM tbl ORDER BY fee DESC LIMIT 1"
    )
    assert result.ok
    assert result.rows[0][0] == "Pune"


def test_group_by_query(fees_artifact: str):
    result = run_table_query(
        fees_artifact,
        "SELECT city, SUM(fee) AS total FROM tbl GROUP BY city ORDER BY city",
    )
    assert result.ok
    assert dict(result.rows) == {"Delhi": 150.0, "Mumbai": 550.0, "Pune": 600.0}


def test_row_limit_is_enforced_and_flagged(fees_artifact: str):
    result = run_table_query(fees_artifact, "SELECT city FROM tbl", row_limit=2)
    assert result.row_count == 2
    assert result.truncated is True


def test_a_rejected_statement_never_reaches_the_engine(fees_artifact: str):
    result = run_table_query(fees_artifact, "DROP TABLE tbl")
    assert not result.ok
    assert "SELECT" in (result.error or "")


def test_a_runaway_query_is_interrupted(fees_artifact: str):
    """DuckDB has no statement_timeout; the connection is interrupted instead."""
    result = run_table_query(
        fees_artifact,
        "SELECT count(*) FROM tbl, range(200000000000)",
        timeout_s=1.0,
    )
    assert not result.ok


def test_external_file_access_is_impossible_even_if_the_guard_were_bypassed(
    fees_artifact: str,
):
    """Defence in depth: the engine's sandbox is a second, independent barrier."""
    import duckdb

    con = duckdb.connect(":memory:")
    try:
        con.execute("SET enable_external_access=false")
        with pytest.raises(Exception):
            con.execute("SELECT * FROM read_csv('/etc/passwd')")
        # DuckDB refuses to re-enable it for the life of the connection.
        with pytest.raises(Exception):
            con.execute("SET enable_external_access=true")
    finally:
        con.close()


def test_results_render_as_markdown_evidence(fees_artifact: str):
    result = run_table_query(fees_artifact, "SELECT city, fee FROM tbl ORDER BY fee")
    markdown = result_to_markdown(result)
    assert "| city | fee |" in markdown
    assert "| --- |" in markdown


# ---------------------------------------------------------------------------
# Artifacts and type coercion
# ---------------------------------------------------------------------------


def test_markdown_grid_round_trips_into_header_and_rows():
    caption, header, rows = parse_markdown_grid(
        "Fees by city\n| city | fee |\n| --- | --- |\n| Pune | Rs 600 |"
    )
    assert caption == "Fees by city"
    assert header == ["city", "fee"]
    assert rows == [["Pune", "Rs 600"]]


def test_currency_prefixed_values_become_numeric_and_keep_their_text():
    """"Rs 250" must be averageable, but "Rs" must not be lost."""
    frame = build_frame(["city", "fee"], [["Pune", "Rs 250"], ["Delhi", "Rs 1,500"]])
    assert "fee" in frame.columns
    assert "fee_raw" in frame.columns
    assert list(frame["fee"]) == [250.0, 1500.0]
    assert list(frame["fee_raw"]) == ["Rs 250", "Rs 1,500"]


def test_a_clean_numeric_column_gets_no_redundant_raw_companion():
    frame = build_frame(["months"], [["12"], ["24"]])
    assert "months" in frame.columns
    assert "months_raw" not in frame.columns


def test_values_that_are_not_a_single_number_stay_text():
    """"Rs 2/1000" is a ratio; reducing it to one number would change its meaning."""
    frame = build_frame(["charge"], [["Rs 2/1000"], ["Rs 40 minimum"]])
    assert str(frame["charge"].dtype) not in ("float64", "int64")


def test_column_names_are_made_sql_safe_and_unique():
    frame = build_frame(["% change", "% change", "1st year"], [["1", "2", "3"]])
    names = list(frame.columns)
    assert all(" " not in n and "%" not in n for n in names)
    assert len(set(names)) == len(names)


def test_write_artifact_and_describe_it(tmp_path: Path):
    artifact = write_artifact(
        document_id="doc-1",
        table_id="doc-1-t0",
        header=["city", "fee"],
        rows=[["Pune", "Rs 600"], ["Delhi", "Rs 150"]],
        caption="Fees by city",
        page=3,
        root=tmp_path,
    )
    assert artifact is not None
    assert Path(artifact.path).is_file()
    assert artifact.row_count == 2

    description = schema_description(artifact)
    # The description is what gets embedded, so it must name the table and columns.
    assert "Fees by city" in description
    assert "city" in description and "fee" in description
    assert "Rows: 2" in description


def test_write_artifact_declines_an_empty_table(tmp_path: Path):
    assert write_artifact(
        document_id="d", table_id="t", header=[], rows=[], root=tmp_path
    ) is None


# ---------------------------------------------------------------------------
# Catalog
# ---------------------------------------------------------------------------


def _schema_chunk(path: str, table_id: str = "t1") -> Chunk:
    return Chunk(
        id="c-1",
        content="Queryable table: Fees",
        document_id="doc-1",
        chunk_index=0,
        metadata={
            "content_type": SCHEMA_CONTENT_TYPE,
            "table_id": table_id,
            "table_artifact_path": path,
            "document_id": "doc-1",
        },
    )


def test_catalog_finds_a_queryable_table(fees_artifact: str):
    entries = find_queryable_tables([_schema_chunk(fees_artifact)])
    assert len(entries) == 1
    assert entries[0].artifact_path == fees_artifact


def test_catalog_ignores_ordinary_chunks():
    plain = Chunk(
        id="c-2", content="prose", document_id="doc-1", chunk_index=0,
        metadata={"content_type": "text"},
    )
    assert find_queryable_tables([plain]) == []


def test_catalog_skips_an_artifact_that_no_longer_exists():
    """A deleted document's schema chunk must not point the agent at a missing file."""
    assert find_queryable_tables([_schema_chunk("/nonexistent/x.parquet")]) == []


# ---------------------------------------------------------------------------
# Agent
# ---------------------------------------------------------------------------


class _FakeLLM:
    """Returns a canned SQL string, recording the prompt it was given."""

    def __init__(self, sql: str) -> None:
        self.sql = sql
        self.prompts: List[str] = []

    async def complete(self, prompt: str, system_prompt: str | None = None, **kwargs: Any):
        self.prompts.append(prompt)
        return type("R", (), {"content": self.sql})()


def _agent(sql: str):
    from packages.retrieval.query_transform.schemas import LLMProviderConfig
    from packages.table_query.agent import TableQueryAgent

    llm = _FakeLLM(sql)
    agent = TableQueryAgent(
        llm_config=LLMProviderConfig(provider="ollama", model="test"),
        llm_client=llm,
    )
    return agent, llm


def _run(agent, payload):
    return asyncio.run(
        agent._execute_internal(AgentInput(data=payload), ExecutionContext(), None)
    )


def test_agent_adds_a_computed_evidence_chunk(fees_artifact: str):
    agent, _llm = _agent("SELECT AVG(fee) AS avg_fee FROM tbl")
    schema = _schema_chunk(fees_artifact)
    result = _run(agent, {"query": "what is the average fee?", "context": [schema]})

    assert result.success
    assert len(result.data) == 2
    evidence = result.data[0]
    assert evidence.metadata["content_type"] == "table_query_result"
    # The SQL travels with the number so the figure is auditable.
    assert "SELECT AVG(fee)" in evidence.content
    assert result.metadata["table_query"]["ran"] is True


def test_the_computed_chunk_comes_first_so_it_survives_context_truncation(
    fees_artifact: str,
):
    """`_build_context_block` fills a char budget in order and then breaks.

    That budget defaults to 4000 while one table chunk can be 4000 on its own, so
    a computed result placed last was dropped before the model ever saw it — and
    the answer came back as "no information available" despite the SQL succeeding.
    """
    agent, _llm = _agent("SELECT AVG(fee) AS avg_fee FROM tbl")
    bulky = [
        Chunk(
            id=f"big-{i}",
            content="x" * 4000,
            document_id="doc-1",
            chunk_index=i,
            metadata={"content_type": "table"},
        )
        for i in range(3)
    ]
    result = _run(
        agent,
        {"query": "average fee", "context": [_schema_chunk(fees_artifact)] + bulky},
    )
    assert result.data[0].metadata["content_type"] == "table_query_result"


def test_agent_is_a_no_op_without_a_queryable_table():
    agent, llm = _agent("SELECT 1 FROM tbl")
    plain = Chunk(
        id="c", content="prose", document_id="d", chunk_index=0,
        metadata={"content_type": "text"},
    )
    result = _run(agent, {"query": "who is the auditor?", "context": [plain]})

    assert result.data == [plain]
    assert result.metadata["table_query"]["ran"] is False
    # No LLM call on a prose question.
    assert llm.prompts == []


def test_agent_falls_back_when_the_model_emits_forbidden_sql(fees_artifact: str):
    agent, _llm = _agent("DROP TABLE tbl")
    schema = _schema_chunk(fees_artifact)
    result = _run(agent, {"query": "delete everything", "context": [schema]})

    # Evidence is left untouched rather than the query failing.
    assert result.success
    assert result.data == [schema]
    assert "error" in result.metadata["table_query"]


def test_agent_falls_back_when_the_model_says_unanswerable(fees_artifact: str):
    agent, _llm = _agent("SELECT 'unanswerable' AS note")
    schema = _schema_chunk(fees_artifact)
    result = _run(agent, {"query": "what colour is the branch?", "context": [schema]})
    assert result.data == [schema]


def test_the_prompt_tells_the_model_about_the_raw_companion_columns(fees_artifact: str):
    agent, llm = _agent("SELECT AVG(fee) FROM tbl")
    _run(agent, {"query": "average fee", "context": [_schema_chunk(fees_artifact)]})
    assert llm.prompts
    prompt = llm.prompts[0]
    assert RELATION_NAME in prompt
    assert "_raw" in prompt


# ---------------------------------------------------------------------------
# Column pruning, row identity, row chunks
# ---------------------------------------------------------------------------

_WIDE_HEADER = ["branch_code", "city", "monthly_fee", "record_uuid", "updated_at", "row_hash"]


def _wide_rows(n: int = 40):
    return [
        [
            f"BR{i:04d}",
            ["Mumbai", "Delhi", "Pune"][i % 3],
            f"Rs {[150, 300, 600][i % 3]}",
            f"{i:08x}-aaaa-bbbb-cccc-{i:012x}",
            "2025-01-01T00:00:00Z",
            f"{i * 7919:016x}",
        ]
        for i in range(n)
    ]


def test_identifier_and_timestamp_columns_are_classified_as_noise():
    from packages.table_query.artifacts import classify_columns

    informative, noise = classify_columns(_WIDE_HEADER, _wide_rows())
    assert informative == ["branch_code", "city", "monthly_fee"]
    assert set(noise) == {"record_uuid", "updated_at", "row_hash"}


def test_a_short_quotable_code_is_not_mistaken_for_noise():
    """`BR0042` is unique but a user would plausibly quote it."""
    from packages.table_query.artifacts import is_noise_column

    assert not is_noise_column("branch_code", [f"BR{i:04d}" for i in range(40)])


def test_pruned_columns_stay_out_of_the_embedded_text(tmp_path):
    from packages.table_query.artifacts import schema_description, write_artifact

    artifact = write_artifact(
        document_id="d", table_id="d-t0", header=_WIDE_HEADER, rows=_wide_rows(),
        caption="Branch fees", root=tmp_path,
    )
    description = schema_description(artifact)
    assert "record_uuid" not in description
    # Sample rows are embedded too, so they must be pruned as well.
    assert "aaaa-bbbb" not in description
    assert "identifier/timestamp column" in description


def test_pruned_columns_are_still_named_to_the_sql_prompt(tmp_path):
    """Pruning the embedding must not make the model think the column is gone."""
    from packages.table_query.artifacts import schema_description, write_artifact
    from packages.table_query.catalog import CatalogEntry

    artifact = write_artifact(
        document_id="d", table_id="d-t0", header=_WIDE_HEADER, rows=_wide_rows(),
        root=tmp_path,
    )
    entry = CatalogEntry(
        table_id="t", document_id="d", artifact_path=artifact.path,
        schema_text=schema_description(artifact), columns=artifact.columns,
    )
    assert "record_uuid" in entry.prompt_schema()


def test_primary_key_is_the_leftmost_unique_non_numeric_column():
    from packages.table_query.artifacts import infer_primary_key

    assert infer_primary_key(_WIDE_HEADER, _wide_rows()) == "branch_code"


def test_no_primary_key_when_no_column_qualifies():
    from packages.table_query.artifacts import infer_primary_key

    assert infer_primary_key(["city"], [["Mumbai"], ["Mumbai"]]) is None


def test_row_chunks_show_original_text_not_the_coerced_number(tmp_path):
    """`Rs 600` must not render as `600.0`; the units are the point."""
    from packages.table_query.artifacts import render_rows, write_artifact

    artifact = write_artifact(
        document_id="d", table_id="d-t0", header=_WIDE_HEADER, rows=_wide_rows(),
        caption="Branch fees", root=tmp_path,
    )
    rendered = render_rows(artifact, _WIDE_HEADER, _wide_rows(), max_rows=100)
    first = rendered[0]["content"]
    assert "Rs 150" in first
    assert "150.0" not in first
    assert "record_uuid" not in first
    assert rendered[0]["primary_key"] == "BR0000"
    assert rendered[0]["row_id"] == "d-t0-r0"


def test_row_rendering_respects_the_cap(tmp_path):
    """One vector per row does not scale; beyond the cap SQL is the only path."""
    from packages.table_query.artifacts import render_rows, write_artifact

    rows = _wide_rows(500)
    artifact = write_artifact(
        document_id="d", table_id="d-t0", header=_WIDE_HEADER, rows=rows, root=tmp_path
    )
    assert len(render_rows(artifact, _WIDE_HEADER, rows, max_rows=10)) == 10


def test_row_identity_survives_the_storage_whitelist():
    """Without this the row chunks are anonymous once indexed."""
    from packages.ingestion.utils.locators import slim_metadata_for_storage

    kept = slim_metadata_for_storage(
        {"row_id": "t-r0", "primary_key": "BR0000", "table_row_index": 0, "bogus": 1}
    )
    assert kept["row_id"] == "t-r0"
    assert kept["primary_key"] == "BR0000"
    assert kept["table_row_index"] == 0
    assert "bogus" not in kept


def test_one_table_cannot_crowd_out_every_other_chunk(fees_artifact: str):
    """The context budget fills in order and stops, so an uncapped table evicts
    everything else retrieved for the rest of the question."""
    agent, _llm = _agent("SELECT AVG(fee) AS avg_fee FROM tbl")
    schema = _schema_chunk(fees_artifact)
    rows = [
        Chunk(
            id=f"row-{i}", content=f"row {i}", document_id="doc-1", chunk_index=i,
            metadata={"content_type": "table_row", "table_id": "t1"},
        )
        for i in range(12)
    ]
    other = Chunk(
        id="prose", content="unrelated prose", document_id="doc-2", chunk_index=0,
        metadata={"content_type": "text"},
    )
    result = _run(agent, {"query": "average fee", "context": [schema] + rows + [other]})

    retrieved_from_t1 = [
        c
        for c in result.data
        if (c.metadata or {}).get("table_id") == "t1"
        and (c.metadata or {}).get("content_type") != "table_query_result"
    ]
    assert len(retrieved_from_t1) <= 5
    # The computed answer stays first, and unrelated evidence survives.
    assert result.data[0].metadata["content_type"] == "table_query_result"
    assert any(c.id == "prose" for c in result.data)


# ---------------------------------------------------------------------------
# Execution Inspector detail
# ---------------------------------------------------------------------------


def _run_with_context(agent, payload, context):
    return asyncio.run(agent._execute_internal(AgentInput(data=payload), context, None))


def _debug_context(plan_step_id: str | None = None):
    context = ExecutionContext()
    context.metadata["capture_step_details"] = True
    if plan_step_id:
        context.metadata["current_step_id"] = plan_step_id
    return context


def test_the_step_detail_carries_the_sql_and_the_rows_it_returned(fees_artifact: str):
    """The SQL and its result set previously reached only the server log."""
    from packages.core.step_details import collected_step_details

    agent, _llm = _agent("SELECT AVG(fee) AS avg_fee FROM tbl")
    context = _debug_context()

    _run_with_context(
        agent,
        {"query": "what is the average fee?", "context": [_schema_chunk(fees_artifact)]},
        context,
    )

    details = collected_step_details(context)
    assert [entry["step_id"] for entry in details] == ["table-query"]
    sections = {section["title"]: section for section in details[0]["sections"]}

    assert "SELECT AVG(fee)" in sections["SQL fired"]["content"]
    assert sections["SQL fired"]["kind"] == "code"
    # The prompt is recorded before the call, so it survives a failed generation.
    assert "SQL prompt" in sections
    rows = sections["Rows returned"]
    assert rows["kind"] == "table"
    assert rows["columns"] == ["avg_fee"]
    assert rows["row_count"] == 1


def test_no_step_detail_is_recorded_without_the_capture_flag(fees_artifact: str):
    from packages.core.step_details import collected_step_details

    agent, _llm = _agent("SELECT AVG(fee) AS avg_fee FROM tbl")
    context = ExecutionContext()

    _run_with_context(
        agent,
        {"query": "what is the average fee?", "context": [_schema_chunk(fees_artifact)]},
        context,
    )

    assert collected_step_details(context) == []


def test_the_table_step_reports_its_duration(fees_artifact: str):
    """Every other emitter sends duration_ms; this one used to omit it, so the
    timeline row showed no timing at all."""
    events: List[dict] = []

    async def listener(event: dict) -> None:
        events.append(event)

    agent, _llm = _agent("SELECT AVG(fee) AS avg_fee FROM tbl")
    context = ExecutionContext()
    context.metadata["step_listener"] = listener

    _run_with_context(
        agent,
        {"query": "what is the average fee?", "context": [_schema_chunk(fees_artifact)]},
        context,
    )

    complete = [event for event in events if event["type"] == "step_complete"]
    assert len(complete) == 1
    assert isinstance(complete[0]["duration_ms"], int)


def test_the_agent_contributes_to_the_plan_step_row_rather_than_making_its_own(
    fees_artifact: str,
):
    """The orchestrator already emits a row for this agent. Emitting under a
    private id produced two timeline rows describing the same query."""
    from packages.core.step_details import collected_step_details

    events: List[dict] = []

    async def listener(event: dict) -> None:
        events.append(event)

    agent, _llm = _agent("SELECT AVG(fee) AS avg_fee FROM tbl")
    context = _debug_context(plan_step_id="plan-step-7")
    context.metadata["step_listener"] = listener

    _run_with_context(
        agent,
        {"query": "what is the average fee?", "context": [_schema_chunk(fees_artifact)]},
        context,
    )

    # Detail and events alike land on the orchestrator's row, not a second one.
    details = collected_step_details(context)
    assert [entry["step_id"] for entry in details] == ["plan-step-7"]
    assert {event["step_id"] for event in events} == {"plan-step-7"}

    sections = {section["title"]: section for section in details[0]["sections"]}
    assert "SELECT AVG(fee)" in sections["SQL fired"]["content"]
    assert sections["Rows returned"]["columns"] == ["avg_fee"]
    assert sections["Rows returned"]["row_count"] == 1


def test_the_agent_does_not_rename_the_row_it_joins(fees_artifact: str):
    """A second name for the same work is what produced two rows. The agent
    contributes detail; the orchestrator's label stands."""
    events: List[dict] = []

    async def listener(event: dict) -> None:
        events.append(event)

    agent, _llm = _agent("SELECT AVG(fee) AS avg_fee FROM tbl")
    context = _debug_context(plan_step_id="plan-step-7")
    context.metadata["step_listener"] = listener

    _run_with_context(
        agent,
        {"query": "what is the average fee?", "context": [_schema_chunk(fees_artifact)]},
        context,
    )

    assert all("label" not in event for event in events)
    assert "1 row(s) computed." in {event.get("detail") for event in events}


# ---------------------------------------------------------------------------
# Table profile — the types the model must actually satisfy
# ---------------------------------------------------------------------------


def test_profile_reports_duckdb_types_not_pandas_ones(fees_artifact: str):
    """The schema chunk says "object"/"str"/"decimal"; DuckDB enforces VARCHAR and
    DECIMAL. A model given the pandas vocabulary is guessing."""
    from packages.table_query.engine import profile_table

    profile = profile_table(fees_artifact)

    assert profile.ok
    types = dict(profile.columns)
    assert types["city"] == "VARCHAR"
    assert types["fee"].startswith("DECIMAL") or types["fee"] == "DOUBLE"
    assert profile.row_count == 4


def test_profile_returns_three_sample_rows(fees_artifact: str):
    from packages.table_query.engine import profile_table

    profile = profile_table(fees_artifact)

    assert len(profile.sample_rows) == 3
    assert profile.sample_columns[0] == "city"
    assert profile.sample_rows[0][0] == "Mumbai"
    # Cells are strings so the payload stays JSON-safe.
    assert all(isinstance(cell, str) for row in profile.sample_rows for cell in row)


def test_a_column_with_a_footnote_marker_stays_varchar(tmp_path: Path):
    """The real-world failure: one "2*" cell keeps the whole column text, so
    comparing it to a bare number is a binder error."""
    from packages.table_query.engine import profile_table

    import pandas as pd

    frame = build_frame(["meetings_held", "meetings_attended"], [["2*", "1"], ["2", "2"]])
    path = tmp_path / "csr.parquet"
    frame.to_parquet(path, index=False)

    types = dict(profile_table(str(path)).columns)
    assert types["meetings_held"] == "VARCHAR"
    assert types["meetings_attended"] != "VARCHAR"


def test_profiling_an_unreadable_table_reports_instead_of_raising():
    """A broken artifact must degrade to ordinary retrieval, not fail the query."""
    from packages.table_query.engine import profile_table

    profile = profile_table("/nonexistent/table.parquet")

    assert profile.ok is False
    assert profile.error
    assert profile.columns == []


# ---------------------------------------------------------------------------
# SQL prompt
# ---------------------------------------------------------------------------


def test_the_prompt_states_every_column_type_and_shows_the_data(fees_artifact: str):
    from packages.table_query.engine import profile_table
    from packages.table_query.prompts import build_sql_prompt

    prompt = build_sql_prompt("average fee?", "Queryable table: Fees", profile_table(fees_artifact))

    assert "city: VARCHAR" in prompt
    assert "Actual column types in DuckDB" in prompt
    assert "First 3 row(s) of the table:" in prompt
    assert "Mumbai" in prompt
    # The rule that would have prevented the binder error.
    assert "TRY_CAST" in prompt


def test_the_prompt_is_unchanged_when_there_is_no_usable_profile(fees_artifact: str):
    """A table that could not be profiled must not degrade the prompt."""
    from packages.table_query.engine import TableProfile
    from packages.table_query.prompts import build_sql_prompt

    without = build_sql_prompt("average fee?", "Queryable table: Fees")
    failed = build_sql_prompt(
        "average fee?", "Queryable table: Fees", TableProfile(error="boom")
    )

    assert failed == without
    assert "Actual column types in DuckDB" not in without


# ---------------------------------------------------------------------------
# Inspector detail on the failure path
# ---------------------------------------------------------------------------


def test_a_failed_query_still_shows_sql_types_sample_and_a_results_note(
    fees_artifact: str,
):
    """The reported bug: on failure the detail collapsed to the error string."""
    from packages.core.step_details import collected_step_details

    # Valid SQL that binds badly — comparing a text column to a number.
    agent, _llm = _agent("SELECT city FROM tbl WHERE city > 5")
    context = _debug_context()

    result = _run_with_context(
        agent, {"query": "which city?", "context": [_schema_chunk(fees_artifact)]}, context
    )
    assert result.metadata["table_query"]["error"]

    sections = {
        section["title"]: section
        for section in collected_step_details(context)[0]["sections"]
    }
    assert "WHERE city > 5" in sections["SQL fired"]["content"]
    assert ["city", "VARCHAR"] in sections["Column types"]["rows"]
    assert sections["Sample rows"]["rows"][0][0] == "Mumbai"
    # The results block explains itself instead of disappearing.
    assert sections["Rows returned"]["rows"] == []
    assert "failed" in sections["Rows returned"]["empty_note"]
    assert sections["Error"]["content"]


def test_a_query_that_matched_nothing_says_so(fees_artifact: str):
    from packages.core.step_details import collected_step_details

    agent, _llm = _agent("SELECT city FROM tbl WHERE city = 'Atlantis'")
    context = _debug_context()

    _run_with_context(
        agent, {"query": "any city?", "context": [_schema_chunk(fees_artifact)]}, context
    )

    sections = {
        section["title"]: section
        for section in collected_step_details(context)[0]["sections"]
    }
    assert sections["Rows returned"]["empty_note"] == "The query returned no rows."


def test_when_the_model_produces_no_sql_the_detail_explains_why(fees_artifact: str):
    """`unanswerable` used to leave both the SQL and the reason blank."""
    from packages.core.step_details import collected_step_details

    agent, _llm = _agent("SELECT 'unanswerable' AS note")
    context = _debug_context()

    _run_with_context(
        agent, {"query": "what is the weather?", "context": [_schema_chunk(fees_artifact)]}, context
    )

    sections = {
        section["title"]: section
        for section in collected_step_details(context)[0]["sections"]
    }
    assert "unanswerable" in sections["Model output (rejected)"]["content"]
    assert sections["SQL fired"]["content"] == "The model produced no usable SQL."


# ---------------------------------------------------------------------------
# Choosing among several tables
# ---------------------------------------------------------------------------


class _ScriptedLLM:
    """Returns a different SQL string per call, recording every prompt."""

    def __init__(self, *responses: str) -> None:
        self.responses = list(responses)
        self.prompts: List[str] = []

    async def complete(self, prompt: str, system_prompt: str | None = None, **kwargs: Any):
        self.prompts.append(prompt)
        content = self.responses.pop(0) if self.responses else "SELECT 'unanswerable' AS note"
        return type("R", (), {"content": content})()


def _scripted_agent(*responses: str):
    from packages.retrieval.query_transform.schemas import LLMProviderConfig
    from packages.table_query.agent import TableQueryAgent

    llm = _ScriptedLLM(*responses)
    agent = TableQueryAgent(
        llm_config=LLMProviderConfig(provider="ollama", model="test"),
        llm_client=llm,
    )
    return agent, llm


@pytest.fixture
def empty_artifact(tmp_path_factory) -> str:
    """A readable table that no sensible query returns rows from."""
    import pandas as pd

    path = tmp_path_factory.mktemp("tables") / "empty.parquet"
    pd.DataFrame({"city": [], "fee": []}).to_parquet(path, index=False)
    return str(path)


def test_an_explicitly_planned_table_wins_over_retrieval_rank(
    fees_artifact: str, empty_artifact: str
):
    """A planner that saw the corpus knows better than the ranking."""
    agent, _llm = _scripted_agent("SELECT AVG(fee) AS avg_fee FROM tbl")
    ranked_first = _schema_chunk(empty_artifact, table_id="t-other")
    planned = _schema_chunk(fees_artifact, table_id="t-fees")
    planned.id = "c-2"

    result = _run(
        agent,
        {
            "query": "average fee?",
            "context": [ranked_first, planned],
            "table_id": "t-fees",
        },
    )

    assert result.metadata["table_query"]["table_id"] == "t-fees"
    assert result.data[0].metadata["content_type"] == "table_query_result"


def test_an_unknown_planned_table_falls_back_to_rank_order(fees_artifact: str):
    """The plan is made before retrieval, so it may name a table this pass missed."""
    agent, _llm = _scripted_agent("SELECT AVG(fee) AS avg_fee FROM tbl")
    schema = _schema_chunk(fees_artifact, table_id="t1")

    result = _run(
        agent,
        {"query": "average fee?", "context": [schema], "table_id": "t-does-not-exist"},
    )

    assert result.success
    assert result.metadata["table_query"]["table_id"] == "t1"


def test_a_table_returning_no_rows_is_followed_by_the_next(
    empty_artifact: str, fees_artifact: str
):
    """Stopping at the first table is how the wrong one silently answers."""
    agent, llm = _scripted_agent(
        "SELECT city FROM tbl",  # against the empty table: no rows
        "SELECT AVG(fee) AS avg_fee FROM tbl",  # against the real one
    )
    first = _schema_chunk(empty_artifact, table_id="t-empty")
    second = _schema_chunk(fees_artifact, table_id="t-fees")
    second.id = "c-2"

    result = _run(agent, {"query": "average fee?", "context": [first, second]})

    assert result.metadata["table_query"]["table_id"] == "t-fees"
    assert len(llm.prompts) == 2
    assert len(result.metadata["table_query"]["tables_tried"]) == 2


def test_the_number_of_tables_tried_is_capped(monkeypatch, empty_artifact: str):
    from packages.table_query.agent import TableQueryAgent

    monkeypatch.setattr(TableQueryAgent, "_max_tables", staticmethod(lambda: 2))
    agent, llm = _scripted_agent(*["SELECT city FROM tbl"] * 5)
    chunks = []
    for index in range(5):
        chunk = _schema_chunk(empty_artifact, table_id=f"t{index}")
        chunk.id = f"c-{index}"
        chunks.append(chunk)

    _run(agent, {"query": "anything?", "context": chunks})

    assert len(llm.prompts) == 2


def test_every_table_tried_is_reported_for_the_inspector(
    empty_artifact: str, fees_artifact: str
):
    agent, _llm = _scripted_agent(
        "SELECT city FROM tbl", "SELECT AVG(fee) AS avg_fee FROM tbl"
    )
    first = _schema_chunk(empty_artifact, table_id="t-empty")
    second = _schema_chunk(fees_artifact, table_id="t-fees")
    second.id = "c-2"

    result = _run(agent, {"query": "average fee?", "context": [first, second]})

    tried = result.metadata["table_query"]["tables_tried"]
    assert tried[0]["outcome"] == "no rows returned"
    assert "row(s)" in tried[1]["outcome"]


# ---------------------------------------------------------------------------
# Retrying a failed statement
# ---------------------------------------------------------------------------


def test_a_failed_statement_is_retried_once_with_the_error(fees_artifact: str):
    """The binder error names the column and type, which is what makes a fix possible."""
    agent, llm = _scripted_agent(
        "SELECT no_such_column FROM tbl",
        "SELECT AVG(fee) AS avg_fee FROM tbl",
    )
    schema = _schema_chunk(fees_artifact)

    result = _run(agent, {"query": "average fee?", "context": [schema]})

    assert result.metadata["table_query"]["row_count"] == 1
    assert len(llm.prompts) == 2
    # The retry prompt must actually carry the failing statement and the message.
    assert "no_such_column" in llm.prompts[1]
    assert "The previous SQL failed" in llm.prompts[1]


def test_a_second_failure_leaves_the_retrieved_text_untouched(fees_artifact: str):
    agent, llm = _scripted_agent(
        "SELECT bad FROM tbl", "SELECT also_bad FROM tbl"
    )
    schema = _schema_chunk(fees_artifact)

    result = _run(agent, {"query": "average fee?", "context": [schema]})

    assert result.success
    assert result.data == [schema]
    assert result.metadata["table_query"]["error"]
    assert len(llm.prompts) == 2


def test_a_retry_is_not_attempted_when_no_sql_was_produced(fees_artifact: str):
    """There is nothing to correct, so a second call would be pure waste."""
    agent, llm = _scripted_agent("SELECT 'unanswerable' AS note")
    schema = _schema_chunk(fees_artifact)

    _run(agent, {"query": "unrelated question?", "context": [schema]})

    assert len(llm.prompts) == 1


def test_a_successful_first_attempt_is_not_retried(fees_artifact: str):
    agent, llm = _scripted_agent("SELECT AVG(fee) AS avg_fee FROM tbl")
    schema = _schema_chunk(fees_artifact)

    _run(agent, {"query": "average fee?", "context": [schema]})

    assert len(llm.prompts) == 1


# ---------------------------------------------------------------------------
# Any table chunk resolves to its table
# ---------------------------------------------------------------------------


def _grid_chunk(table_id: str = "t1", document_id: str = "doc-1") -> Chunk:
    """The markdown grid — what retrieval most often surfaces, and what used to
    resolve to nothing because it carries no artifact path."""
    return Chunk(
        id="grid-1",
        content="| city | fee |\n| --- | --- |\n| Mumbai | 250 |",
        document_id=document_id,
        chunk_index=0,
        metadata={
            "content_type": "table",
            "table_id": table_id,
            "document_id": document_id,
            "table_columns": ["city", "fee"],
            "table_caption": "Fees by city",
        },
    )


def _row_chunk(path: str, table_id: str = "t1") -> Chunk:
    return Chunk(
        id="row-1",
        content="city: Mumbai; fee: 250",
        document_id="doc-1",
        chunk_index=1,
        metadata={
            "content_type": "table_row",
            "table_id": table_id,
            "document_id": "doc-1",
            "table_artifact_path": path,
        },
    )


@pytest.fixture
def conventional_artifact(tmp_path, monkeypatch) -> str:
    """An artifact at the path ingestion would have written it to."""
    import pandas as pd

    root = tmp_path / "tables"
    (root / "doc-1").mkdir(parents=True)
    path = root / "doc-1" / "t1.parquet"
    pd.DataFrame({"city": ["Mumbai", "Delhi"], "fee": [250.0, 150.0]}).to_parquet(path)
    monkeypatch.setattr(
        "packages.table_query.artifacts.artifact_dir", lambda: root
    )
    return str(path)


def test_a_grid_chunk_resolves_by_convention(conventional_artifact: str):
    """It carries no artifact path, but table_id and document_id determine one."""
    entries = find_queryable_tables([_grid_chunk()])

    assert len(entries) == 1
    assert entries[0].artifact_path == conventional_artifact
    assert entries[0].caption == "Fees by city"


def test_a_grid_chunk_with_no_artifact_is_still_rejected(monkeypatch, tmp_path):
    """Most small tables are markdown-only; a derived path must not invent one."""
    monkeypatch.setattr(
        "packages.table_query.artifacts.artifact_dir", lambda: tmp_path
    )

    assert find_queryable_tables([_grid_chunk()]) == []


def test_a_row_chunk_resolves_from_its_own_metadata(fees_artifact: str):
    entries = find_queryable_tables([_row_chunk(fees_artifact)])

    assert len(entries) == 1
    assert entries[0].artifact_path == fees_artifact


def test_one_table_retrieved_three_ways_is_queried_once(fees_artifact: str):
    """Grid, rows and schema for one table must not become three candidates."""
    entries = find_queryable_tables(
        [
            _grid_chunk(table_id="t1"),
            _row_chunk(fees_artifact, table_id="t1"),
            _schema_chunk(fees_artifact, table_id="t1"),
        ]
    )

    assert len(entries) == 1
    # The schema chunk is the richest description, so it wins whichever ranked first.
    assert "Queryable table: Fees" in entries[0].schema_text


def test_the_table_keeps_the_rank_where_it_was_first_seen(fees_artifact: str, tmp_path):
    import pandas as pd

    other = tmp_path / "other.parquet"
    pd.DataFrame({"a": [1]}).to_parquet(other)

    entries = find_queryable_tables(
        [
            _grid_chunk(table_id="t1"),
            _schema_chunk(str(other), table_id="t2"),
            _schema_chunk(fees_artifact, table_id="t1"),
        ]
    )

    assert [e.table_id for e in entries] == ["t1", "t2"]


def test_a_grid_chunk_does_not_offer_display_headers_as_columns(
    conventional_artifact: str,
):
    """"Board Governance, Remuneration & Nomination" is not a Parquet column name."""
    entries = find_queryable_tables([_grid_chunk()])

    assert entries[0].columns == []


def test_a_chunk_naming_no_table_is_ignored():
    plain = Chunk(id="p", content="prose", document_id="doc-1", chunk_index=0,
                  metadata={"content_type": "text"})

    assert find_queryable_tables([plain]) == []


# ---------------------------------------------------------------------------
# Every table present gets queried
# ---------------------------------------------------------------------------


def test_two_tables_both_answer_and_both_become_evidence(fees_artifact: str, tmp_path):
    """A question can span two tables; answering from one silently drops the other."""
    import pandas as pd

    second = tmp_path / "headcount.parquet"
    pd.DataFrame({"city": ["Mumbai"], "staff": [12]}).to_parquet(second)

    agent, llm = _scripted_agent(
        "SELECT AVG(fee) AS avg_fee FROM tbl",
        "SELECT SUM(staff) AS total FROM tbl",
    )
    a = _schema_chunk(fees_artifact, table_id="t-fees")
    b = _schema_chunk(str(second), table_id="t-staff")
    b.id = "c-2"

    result = _run(agent, {"query": "fees and headcount?", "context": [a, b]})

    report = result.metadata["table_query"]
    assert [t["table_id"] for t in report["tables_answered"]] == ["t-fees", "t-staff"]
    # One computed chunk per answering table, both ahead of the retrieved chunks.
    assert [c.metadata["content_type"] for c in result.data[:2]] == [
        "table_query_result",
        "table_query_result",
    ]
    assert len(llm.prompts) == 2


def test_a_table_that_cannot_answer_costs_one_call_and_contributes_nothing(
    fees_artifact: str, tmp_path
):
    import pandas as pd

    second = tmp_path / "other.parquet"
    pd.DataFrame({"x": [1]}).to_parquet(second)

    agent, _llm = _scripted_agent(
        "SELECT AVG(fee) AS avg_fee FROM tbl",
        "SELECT 'unanswerable' AS note",
    )
    a = _schema_chunk(fees_artifact, table_id="t-fees")
    b = _schema_chunk(str(second), table_id="t-other")
    b.id = "c-2"

    result = _run(agent, {"query": "average fee?", "context": [a, b]})

    report = result.metadata["table_query"]
    assert [t["table_id"] for t in report["tables_answered"]] == ["t-fees"]
    assert report["table_id"] == "t-fees"


def test_candidates_are_queried_concurrently(fees_artifact: str, tmp_path):
    """Three tables should cost about one table's latency, not three."""
    import asyncio as _asyncio
    import pandas as pd
    from packages.retrieval.query_transform.schemas import LLMProviderConfig
    from packages.table_query.agent import TableQueryAgent

    paths = []
    for i in range(3):
        p = tmp_path / f"t{i}.parquet"
        pd.DataFrame({"city": ["Mumbai"], "fee": [250.0]}).to_parquet(p)
        paths.append(str(p))

    class _SlowLLM:
        def __init__(self):
            self.concurrent = 0
            self.peak = 0

        async def complete(self, prompt, system_prompt=None, **kwargs):
            self.concurrent += 1
            self.peak = max(self.peak, self.concurrent)
            await _asyncio.sleep(0.02)
            self.concurrent -= 1
            return type("R", (), {"content": "SELECT AVG(fee) AS avg_fee FROM tbl"})()

    llm = _SlowLLM()
    agent = TableQueryAgent(
        llm_config=LLMProviderConfig(provider="ollama", model="test"), llm_client=llm
    )
    chunks = []
    for i, p in enumerate(paths):
        c = _schema_chunk(p, table_id=f"t{i}")
        c.id = f"c-{i}"
        chunks.append(c)

    _run(agent, {"query": "average fee?", "context": chunks})

    assert llm.peak == 3


def test_the_combined_row_budget_is_shared_across_tables(
    monkeypatch, tmp_path, fees_artifact: str
):
    """One wide result must not evict the others or the prose."""
    import pandas as pd
    from packages.shared.config import Settings

    settings = Settings()
    settings.table.sql_total_row_limit = 4
    monkeypatch.setattr("packages.shared.config.get_settings", lambda: settings)

    wide = tmp_path / "wide.parquet"
    pd.DataFrame({"city": [f"c{i}" for i in range(50)]}).to_parquet(wide)

    agent, _llm = _scripted_agent("SELECT city FROM tbl", "SELECT city FROM tbl")
    a = _schema_chunk(fees_artifact, table_id="t-small")
    b = _schema_chunk(str(wide), table_id="t-wide")
    b.id = "c-2"

    result = _run(agent, {"query": "cities?", "context": [a, b]})

    computed = [c for c in result.data if c.metadata.get("content_type") == "table_query_result"]
    assert len(computed) == 2

    def _data_rows(chunk) -> int:
        # Every rendered table is a header row, a separator, then the data.
        pipe_lines = [ln for ln in chunk.content.splitlines() if ln.startswith("| ")]
        return max(0, len(pipe_lines) - 2)

    # Rows rendered across both chunks stay within the shared budget, and the wide
    # table did not consume it alone.
    assert sum(_data_rows(c) for c in computed) <= 4
    assert all(_data_rows(c) > 0 for c in computed)


def test_a_planned_table_absent_from_retrieval_is_resolved_from_the_catalog(
    fees_artifact: str, tmp_path
):
    """The plan is made before retrieval runs, so it can name a table it missed."""
    import pandas as pd

    other = tmp_path / "other.parquet"
    pd.DataFrame({"x": [1]}).to_parquet(other)

    agent, _llm = _scripted_agent("SELECT AVG(fee) AS avg_fee FROM tbl")
    retrieved = _schema_chunk(str(other), table_id="t-other")
    catalogued = _schema_chunk(fees_artifact, table_id="t-fees")
    catalogued.id = "cat-1"

    result = _run(
        agent,
        {
            "query": "average fee?",
            "context": [retrieved],
            "catalog": [catalogued],
            "table_id": "t-fees",
        },
    )

    assert result.metadata["table_query"]["table_id"] == "t-fees"
