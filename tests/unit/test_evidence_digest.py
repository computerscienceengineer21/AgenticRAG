"""Tests for the corpus digest that makes query planning data-aware."""

from __future__ import annotations

import pandas as pd
import pytest

from packages.orchestration.evidence_digest import (
    PREVIEW_CHARS,
    EvidenceDigest,
    build_evidence_digest,
)
from packages.shared.types import Chunk


def _chunk(chunk_id: str, content: str, **metadata) -> Chunk:
    return Chunk(
        id=chunk_id,
        content=content,
        document_id=metadata.pop("document_id", "doc-1"),
        chunk_index=0,
        metadata=metadata,
    )


@pytest.fixture
def table_artifact(tmp_path):
    """A real Parquet artifact, so the digest can profile it as production would."""
    path = tmp_path / "fees.parquet"
    pd.DataFrame(
        {
            "branch": ["BR0001", "BR0002", "BR0003"],
            "monthly_fee": [250.0, 300.0, 150.0],
        }
    ).to_parquet(path)
    return str(path)


def _schema_chunk(artifact_path: str, table_id: str = "tbl-1") -> Chunk:
    return _chunk(
        "chunk-schema",
        "Table: branch fees\n- branch (str)\n- monthly_fee (decimal)",
        content_type="table_schema",
        table_artifact_path=artifact_path,
        table_id=table_id,
        table_caption="Branch fees",
        table_columns=["branch", "monthly_fee"],
        page_start=4,
    )


# ---------------------------------------------------------------------------
# Passage previews
# ---------------------------------------------------------------------------


def test_previews_carry_a_locator_and_are_truncated():
    long_text = "revenue " * 200
    digest = build_evidence_digest([_chunk("c1", long_text, filename="report.pdf", page_start=12)])

    assert digest.probe_chunk_count == 1
    preview = digest.chunk_previews[0]
    assert preview.filename == "report.pdf"
    assert preview.page == 12
    assert len(preview.preview) <= PREVIEW_CHARS + 1  # + the ellipsis
    assert preview.preview.endswith("…")


def test_preview_count_is_capped():
    chunks = [_chunk(f"c{i}", f"passage {i}") for i in range(50)]

    digest = build_evidence_digest(chunks, max_previews=5)

    assert len(digest.chunk_previews) == 5
    assert digest.probe_chunk_count == 50


def test_document_types_and_facets_are_deduplicated():
    digest = build_evidence_digest(
        [
            _chunk("c1", "a", document_type="annual_report", section="Risk"),
            _chunk("c2", "b", document_type="annual_report", section="Risk"),
            _chunk("c3", "c", document_type="policy", section="Fees"),
        ]
    )

    assert digest.document_types == ["annual_report", "policy"]
    assert digest.metadata_facets["section"] == ["Risk", "Fees"]


# ---------------------------------------------------------------------------
# Tables — the reason the digest exists
# ---------------------------------------------------------------------------


def test_a_schema_chunk_surfaces_as_a_queryable_table(table_artifact):
    digest = build_evidence_digest([_schema_chunk(table_artifact)])

    assert digest.table_ids() == ["tbl-1"]
    table = digest.tables[0]
    assert table.caption == "Branch fees"
    assert table.page == 4
    # Profiled against DuckDB, so the planner sees SQL types rather than pandas ones.
    assert dict(table.column_types)["monthly_fee"].upper().startswith("DOUBLE")
    assert table.row_count == 3


def test_schema_chunks_are_not_repeated_as_passage_previews(table_artifact):
    """The schema chunk is boilerplate; it belongs under TABLES, not as prose."""
    digest = build_evidence_digest(
        [_schema_chunk(table_artifact), _chunk("c1", "Fees rose in FY25.", filename="r.pdf")]
    )

    assert [p.chunk_id for p in digest.chunk_previews] == ["c1"]
    assert len(digest.tables) == 1


def test_a_table_whose_artifact_is_missing_is_dropped(tmp_path):
    """An unreadable table must not be offered to the planner as queryable."""
    digest = build_evidence_digest([_schema_chunk(str(tmp_path / "gone.parquet"))])

    assert digest.tables == []
    assert digest.table_ids() == []


def test_table_count_is_capped(table_artifact):
    chunks = [_schema_chunk(table_artifact, table_id=f"tbl-{i}") for i in range(6)]

    digest = build_evidence_digest(chunks, max_tables=2)

    assert len(digest.tables) == 2


# ---------------------------------------------------------------------------
# Prompt rendering
# ---------------------------------------------------------------------------


def test_prompt_block_names_table_ids_the_planner_may_use(table_artifact):
    digest = build_evidence_digest([_schema_chunk(table_artifact), _chunk("c1", "prose")])

    block = digest.to_prompt_block()

    assert "table_id: tbl-1" in block
    assert "Branch fees" in block
    assert "monthly_fee" in block


def test_truncation_drops_passages_but_never_tables(table_artifact):
    """A lost preview costs colour; a lost table costs the planner a capability."""
    chunks = [_schema_chunk(table_artifact)] + [
        _chunk(f"c{i}", "x" * 300, filename=f"f{i}.pdf") for i in range(30)
    ]

    block = build_evidence_digest(chunks, max_previews=30).to_prompt_block(max_chars=600)

    assert "table_id: tbl-1" in block
    assert "further passages omitted" in block


def test_empty_probe_yields_an_empty_digest():
    digest = build_evidence_digest([])

    assert digest.is_empty
    assert digest.to_prompt_block() == ""
    assert EvidenceDigest().is_empty


def test_digest_round_trips_to_a_serialisable_dict(table_artifact):
    digest = build_evidence_digest([_schema_chunk(table_artifact), _chunk("c1", "prose")])

    payload = digest.to_dict()

    assert payload["probe_chunk_count"] == 2
    assert payload["tables"][0]["table_id"] == "tbl-1"
    assert payload["chunk_previews"][0]["chunk_id"] == "c1"
    # Must survive JSON encoding: it rides on Query.metadata and the debug payload.
    import json

    assert json.loads(json.dumps(payload)) == payload


# ---------------------------------------------------------------------------
# Catalogued tables — discovery that does not depend on ranking
# ---------------------------------------------------------------------------


def test_a_catalogued_table_reaches_the_planner_though_retrieval_missed_it(
    table_artifact,
):
    """The measured failure: the table ranked 87th, far outside any top_k."""
    prose = _chunk("c1", "Committees met several times during the year.")
    catalogued = _schema_chunk(table_artifact, table_id="tbl-committees")

    digest = build_evidence_digest([prose], catalog_chunks=[catalogued])

    assert digest.table_ids() == ["tbl-committees"]
    assert digest.tables[0].retrieved is False


def test_a_retrieved_table_is_listed_before_a_catalogued_one(table_artifact, tmp_path):
    """Ranking is weak evidence, but it is not no evidence."""
    import pandas as pd

    other = tmp_path / "other.parquet"
    pd.DataFrame({"a": [1]}).to_parquet(other)

    retrieved = _schema_chunk(table_artifact, table_id="tbl-retrieved")
    catalogued = _schema_chunk(str(other), table_id="tbl-catalogued")

    digest = build_evidence_digest([retrieved], catalog_chunks=[catalogued])

    assert digest.table_ids() == ["tbl-retrieved", "tbl-catalogued"]
    assert digest.tables[0].retrieved is True


def test_a_table_found_both_ways_is_listed_once(table_artifact):
    chunk = _schema_chunk(table_artifact, table_id="tbl-1")

    digest = build_evidence_digest([chunk], catalog_chunks=[chunk])

    assert digest.table_ids() == ["tbl-1"]


def test_catalogued_tables_do_not_inflate_the_passage_count(table_artifact):
    """probe_chunk_count describes the probe, not the catalog."""
    digest = build_evidence_digest(
        [_chunk("c1", "prose")], catalog_chunks=[_schema_chunk(table_artifact)]
    )

    assert digest.probe_chunk_count == 1


def test_the_prompt_lists_columns_compactly_not_whole_schemas(table_artifact):
    """A twenty-table catalog of full descriptions would crowd out everything else."""
    chunks = [
        _schema_chunk(table_artifact, table_id=f"tbl-{i}") for i in range(8)
    ]

    block = build_evidence_digest([], catalog_chunks=chunks).to_prompt_block()

    assert "columns: branch, monthly_fee" in block
    # The verbose ingest description must not be pasted in wholesale.
    assert "Sample rows:" not in block


def test_a_table_legend_reaches_the_prompt(table_artifact):
    """Without it the planner cannot know a column of 'C' answers about chairpersons."""
    chunk = _schema_chunk(table_artifact, table_id="tbl-1")
    chunk.metadata["table_notes"] = ["C: Chairperson", "M: Member"]

    block = build_evidence_digest([], catalog_chunks=[chunk]).to_prompt_block()

    assert "note: C: Chairperson" in block
