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
