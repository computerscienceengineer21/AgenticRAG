"""
Unit tests for all QueryTransform tools.

Each tool is tested in isolation with a MockLLMClient.
No real LLM calls are made.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from uuid import uuid4

import pytest

from packages.retrieval.query_transform.schemas import (
    AnswerType,
    QueryTransformState,
    RetrievalStrategy,
    ToolConfig,
)
from packages.retrieval.query_transform.tools.acronym_expansion import AcronymExpansionTool
from packages.retrieval.query_transform.tools.ambiguity_detection import AmbiguityDetectionTool
from packages.retrieval.query_transform.tools.decomposition import DecompositionTool
from packages.retrieval.query_transform.tools.entity_extraction import EntityExtractionTool
from packages.retrieval.query_transform.tools.hyde import HyDETool
from packages.retrieval.query_transform.tools.keyword_generation import KeywordGenerationTool
from packages.retrieval.query_transform.tools.metadata_inference import MetadataInferenceTool
from packages.retrieval.query_transform.tools.query_expansion import QueryExpansionTool
from packages.retrieval.query_transform.tools.query_rewrite import QueryRewriteTool
from packages.retrieval.query_transform.tools.retrieval_strategy import RetrievalStrategyTool
from packages.retrieval.query_transform.tools.semantic_expansion import SemanticExpansionTool
from packages.retrieval.query_transform.tools.synonym_expansion import SynonymExpansionTool
from packages.retrieval.query_transform.tools.temporal_constraint import TemporalConstraintTool

# conftest fixtures: mock_llm, prompt_registry, prompt_renderer, tool_config, base_state


# ---------------------------------------------------------------------------
# AmbiguityDetectionTool
# ---------------------------------------------------------------------------


class TestAmbiguityDetectionTool:
    @pytest.mark.asyncio
    async def test_high_ambiguity_rewrites_working_query(
        self, mock_llm, prompt_registry, prompt_renderer, tool_config, base_state
    ) -> None:
        mock_llm.set_default(
            json.dumps({
                "ambiguity_score": 0.85,
                "ambiguity_reasons": ["pronoun reference unclear"],
                "clarified_query": "What is retrieval-augmented generation in NLP?",
            })
        )
        tool = AmbiguityDetectionTool(
            mock_llm, prompt_registry, prompt_renderer, ambiguity_threshold=0.6
        )
        result = await tool.run(base_state, tool_config)

        assert result.success is True
        assert base_state.ambiguity_score == pytest.approx(0.85)
        assert base_state.working_query == "What is retrieval-augmented generation in NLP?"
        assert len(base_state.transformations) == 1

    @pytest.mark.asyncio
    async def test_low_ambiguity_preserves_working_query(
        self, mock_llm, prompt_registry, prompt_renderer, tool_config, base_state
    ) -> None:
        original = base_state.working_query
        mock_llm.set_default(
            json.dumps({
                "ambiguity_score": 0.2,
                "ambiguity_reasons": [],
                "clarified_query": "some clarification",
            })
        )
        tool = AmbiguityDetectionTool(
            mock_llm, prompt_registry, prompt_renderer, ambiguity_threshold=0.6
        )
        await tool.run(base_state, tool_config)

        # Below threshold — working query must not change
        assert base_state.working_query == original
        assert base_state.ambiguity_score == pytest.approx(0.2)

    @pytest.mark.asyncio
    async def test_llm_failure_returns_graceful_result(
        self, mock_llm, prompt_registry, prompt_renderer, tool_config, base_state
    ) -> None:
        mock_llm.set_default("not valid json {{{{")
        tool = AmbiguityDetectionTool(mock_llm, prompt_registry, prompt_renderer)
        result = await tool.run(base_state, tool_config)
        # BaseTool.run() catches exceptions → success=False, never raises
        assert result.success is False
        assert result.error is not None


# ---------------------------------------------------------------------------
# QueryRewriteTool
# ---------------------------------------------------------------------------


class TestQueryRewriteTool:
    @pytest.mark.asyncio
    async def test_generates_rewrites_and_normalizes(
        self, mock_llm, prompt_registry, prompt_renderer, tool_config, base_state
    ) -> None:
        mock_llm.set_default(
            json.dumps({
                "rewritten_queries": ["RAG explained", "How does RAG work?", "RAG overview"],
                "normalized_query": "What is retrieval-augmented generation (RAG)?",
            })
        )
        tool = QueryRewriteTool(mock_llm, prompt_registry, prompt_renderer, max_queries=3)
        result = await tool.run(base_state, tool_config)

        assert result.success is True
        assert len(base_state.rewritten_queries) == 3
        assert base_state.working_query == "What is retrieval-augmented generation (RAG)?"

    @pytest.mark.asyncio
    async def test_respects_max_queries_cap(
        self, mock_llm, prompt_registry, prompt_renderer, tool_config, base_state
    ) -> None:
        mock_llm.set_default(
            json.dumps({
                "rewritten_queries": ["q1", "q2", "q3", "q4", "q5"],
                "normalized_query": "normalized",
            })
        )
        tool = QueryRewriteTool(mock_llm, prompt_registry, prompt_renderer, max_queries=2)
        await tool.run(base_state, tool_config)
        assert len(base_state.rewritten_queries) == 2

    @pytest.mark.asyncio
    async def test_empty_normalized_query_preserves_working(
        self, mock_llm, prompt_registry, prompt_renderer, tool_config, base_state
    ) -> None:
        original = base_state.working_query
        mock_llm.set_default(
            json.dumps({"rewritten_queries": ["r1"], "normalized_query": ""})
        )
        tool = QueryRewriteTool(mock_llm, prompt_registry, prompt_renderer)
        await tool.run(base_state, tool_config)
        assert base_state.working_query == original


# ---------------------------------------------------------------------------
# KeywordGenerationTool
# ---------------------------------------------------------------------------


class TestKeywordGenerationTool:
    @pytest.mark.asyncio
    async def test_populates_keyword_queries(
        self, mock_llm, prompt_registry, prompt_renderer, tool_config, base_state
    ) -> None:
        mock_llm.set_default(
            json.dumps({"keyword_queries": ["RAG retrieval", "augmented generation LLM"]})
        )
        tool = KeywordGenerationTool(mock_llm, prompt_registry, prompt_renderer, max_queries=3)
        result = await tool.run(base_state, tool_config)

        assert result.success is True
        assert len(base_state.keyword_queries) == 2
        assert "RAG retrieval" in base_state.keyword_queries

    @pytest.mark.asyncio
    async def test_records_transformation(
        self, mock_llm, prompt_registry, prompt_renderer, tool_config, base_state
    ) -> None:
        mock_llm.set_default(json.dumps({"keyword_queries": ["kw1"]}))
        tool = KeywordGenerationTool(mock_llm, prompt_registry, prompt_renderer)
        await tool.run(base_state, tool_config)
        assert any(t["tool"] == "keyword_generation" for t in base_state.transformations)


# ---------------------------------------------------------------------------
# SemanticExpansionTool
# ---------------------------------------------------------------------------


class TestSemanticExpansionTool:
    @pytest.mark.asyncio
    async def test_populates_semantic_queries(
        self, mock_llm, prompt_registry, prompt_renderer, tool_config, base_state
    ) -> None:
        mock_llm.set_default(
            json.dumps({"semantic_queries": ["dense retrieval with LLM", "vector search RAG"]})
        )
        tool = SemanticExpansionTool(mock_llm, prompt_registry, prompt_renderer, max_queries=3)
        result = await tool.run(base_state, tool_config)

        assert result.success is True
        assert len(base_state.semantic_queries) == 2


# ---------------------------------------------------------------------------
# DecompositionTool
# ---------------------------------------------------------------------------


class TestDecompositionTool:
    @pytest.mark.asyncio
    async def test_decomposes_complex_query(
        self, mock_llm, prompt_registry, prompt_renderer, tool_config, base_state
    ) -> None:
        mock_llm.set_default(
            json.dumps({
                "decomposed_queries": ["What is RAG?", "How does fine-tuning work?"],
                "requires_decomposition": True,
            })
        )
        tool = DecompositionTool(mock_llm, prompt_registry, prompt_renderer, max_queries=5)
        result = await tool.run(base_state, tool_config)

        assert result.success is True
        assert len(base_state.decomposed_queries) == 2
        assert result.metadata["requires_decomposition"] is True

    @pytest.mark.asyncio
    async def test_simple_query_not_decomposed(
        self, mock_llm, prompt_registry, prompt_renderer, tool_config, base_state
    ) -> None:
        mock_llm.set_default(
            json.dumps({"decomposed_queries": [], "requires_decomposition": False})
        )
        tool = DecompositionTool(mock_llm, prompt_registry, prompt_renderer)
        await tool.run(base_state, tool_config)
        assert base_state.decomposed_queries == []


# ---------------------------------------------------------------------------
# EntityExtractionTool
# ---------------------------------------------------------------------------


class TestEntityExtractionTool:
    @pytest.mark.asyncio
    async def test_extracts_entities_and_topics(
        self, mock_llm, prompt_registry, prompt_renderer, tool_config, base_state
    ) -> None:
        mock_llm.set_default(
            json.dumps({
                "entities": ["RAG", "LLM"],
                "topics": ["NLP", "information retrieval"],
                "document_types": ["paper", "tutorial"],
                "expected_answer_type": "long_explanation",
            })
        )
        tool = EntityExtractionTool(mock_llm, prompt_registry, prompt_renderer)
        result = await tool.run(base_state, tool_config)

        assert result.success is True
        assert "RAG" in base_state.extracted_entities
        assert "NLP" in base_state.inferred_topics
        assert base_state.expected_answer_type == AnswerType.LONG_EXPLANATION
        assert "paper" in base_state.inferred_document_types

    @pytest.mark.asyncio
    async def test_unknown_answer_type_falls_back(
        self, mock_llm, prompt_registry, prompt_renderer, tool_config, base_state
    ) -> None:
        mock_llm.set_default(
            json.dumps({
                "entities": [],
                "topics": [],
                "document_types": [],
                "expected_answer_type": "not_a_real_type",
            })
        )
        tool = EntityExtractionTool(mock_llm, prompt_registry, prompt_renderer)
        await tool.run(base_state, tool_config)
        assert base_state.expected_answer_type == AnswerType.UNKNOWN


# ---------------------------------------------------------------------------
# TemporalConstraintTool
# ---------------------------------------------------------------------------


class TestTemporalConstraintTool:
    @pytest.mark.asyncio
    async def test_infers_temporal_constraint(
        self, mock_llm, prompt_registry, prompt_renderer, tool_config, base_state
    ) -> None:
        mock_llm.set_default(
            json.dumps({
                "has_temporal_constraint": True,
                "after": "2024-01-01T00:00:00+00:00",
                "before": None,
                "relative_expression": "since 2024",
            })
        )
        tool = TemporalConstraintTool(mock_llm, prompt_registry, prompt_renderer)
        result = await tool.run(base_state, tool_config)

        assert result.success is True
        assert base_state.temporal_constraint is not None
        assert base_state.temporal_constraint.relative_expression == "since 2024"
        assert "date_after" in base_state.metadata_filters

    @pytest.mark.asyncio
    async def test_no_temporal_constraint(
        self, mock_llm, prompt_registry, prompt_renderer, tool_config, base_state
    ) -> None:
        mock_llm.set_default(
            json.dumps({
                "has_temporal_constraint": False,
                "after": None,
                "before": None,
                "relative_expression": None,
            })
        )
        tool = TemporalConstraintTool(mock_llm, prompt_registry, prompt_renderer)
        await tool.run(base_state, tool_config)
        assert base_state.temporal_constraint is None
        assert "date_after" not in base_state.metadata_filters

    @pytest.mark.asyncio
    async def test_invalid_iso_date_handled_gracefully(
        self, mock_llm, prompt_registry, prompt_renderer, tool_config, base_state
    ) -> None:
        mock_llm.set_default(
            json.dumps({
                "has_temporal_constraint": True,
                "after": "not-a-date",
                "before": None,
                "relative_expression": "recently",
            })
        )
        tool = TemporalConstraintTool(mock_llm, prompt_registry, prompt_renderer)
        result = await tool.run(base_state, tool_config)
        # Should succeed but after should be None (parse failed)
        assert result.success is True
        assert base_state.temporal_constraint is not None
        assert base_state.temporal_constraint.after is None


# ---------------------------------------------------------------------------
# MetadataInferenceTool
# ---------------------------------------------------------------------------


class TestMetadataInferenceTool:
    @pytest.mark.asyncio
    async def test_infers_and_merges_filters(
        self, mock_llm, prompt_registry, prompt_renderer, tool_config, base_state
    ) -> None:
        mock_llm.set_default(
            json.dumps({"metadata_filters": {"source": "docs", "language": "en"}})
        )
        tool = MetadataInferenceTool(mock_llm, prompt_registry, prompt_renderer)
        result = await tool.run(base_state, tool_config)

        assert result.success is True
        assert base_state.metadata_filters["source"] == "docs"
        assert base_state.metadata_filters["language"] == "en"

    @pytest.mark.asyncio
    async def test_does_not_overwrite_existing_filters(
        self, mock_llm, prompt_registry, prompt_renderer, tool_config, base_state
    ) -> None:
        base_state.metadata_filters["date_after"] = "2024-01-01"  # set by temporal tool
        mock_llm.set_default(
            json.dumps({"metadata_filters": {"date_after": "2020-01-01", "source": "wiki"}})
        )
        tool = MetadataInferenceTool(mock_llm, prompt_registry, prompt_renderer)
        await tool.run(base_state, tool_config)
        # Existing key must not be overwritten
        assert base_state.metadata_filters["date_after"] == "2024-01-01"
        assert base_state.metadata_filters["source"] == "wiki"


# ---------------------------------------------------------------------------
# HyDETool
# ---------------------------------------------------------------------------


class TestHyDETool:
    @pytest.mark.asyncio
    async def test_generates_hypothetical_document(
        self, mock_llm, prompt_registry, prompt_renderer, tool_config, base_state
    ) -> None:
        mock_llm.set_default(
            json.dumps({
                "hypothetical_document": (
                    "RAG is a technique that combines retrieval with generation..."
                )
            })
        )
        tool = HyDETool(mock_llm, prompt_registry, prompt_renderer)
        result = await tool.run(base_state, tool_config)

        assert result.success is True
        assert base_state.hypothetical_document is not None
        assert "RAG" in base_state.hypothetical_document

    @pytest.mark.asyncio
    async def test_empty_document_not_stored(
        self, mock_llm, prompt_registry, prompt_renderer, tool_config, base_state
    ) -> None:
        mock_llm.set_default(json.dumps({"hypothetical_document": ""}))
        tool = HyDETool(mock_llm, prompt_registry, prompt_renderer)
        await tool.run(base_state, tool_config)
        assert base_state.hypothetical_document is None


# ---------------------------------------------------------------------------
# RetrievalStrategyTool
# ---------------------------------------------------------------------------


class TestRetrievalStrategyTool:
    @pytest.mark.asyncio
    async def test_selects_valid_strategy(
        self, mock_llm, prompt_registry, prompt_renderer, tool_config, base_state
    ) -> None:
        mock_llm.set_default(
            json.dumps({
                "retrieval_strategy": "hybrid",
                "reasoning": "Query has both keyword and semantic signals.",
                "top_k": 15,
                "use_mmr": True,
                "fetch_parent_chunks": False,
            })
        )
        tool = RetrievalStrategyTool(mock_llm, prompt_registry, prompt_renderer)
        result = await tool.run(base_state, tool_config)

        assert result.success is True
        assert base_state.retrieval_strategy == RetrievalStrategy.HYBRID
        assert base_state.retriever_hints.top_k == 15
        assert base_state.retriever_hints.use_mmr is True

    @pytest.mark.asyncio
    async def test_unknown_strategy_falls_back_to_default(
        self, mock_llm, prompt_registry, prompt_renderer, tool_config, base_state
    ) -> None:
        mock_llm.set_default(
            json.dumps({
                "retrieval_strategy": "not_a_real_strategy",
                "reasoning": "...",
                "top_k": 10,
                "use_mmr": False,
                "fetch_parent_chunks": False,
            })
        )
        tool = RetrievalStrategyTool(
            mock_llm, prompt_registry, prompt_renderer,
            default_strategy=RetrievalStrategy.SEMANTIC,
        )
        await tool.run(base_state, tool_config)
        assert base_state.retrieval_strategy == RetrievalStrategy.SEMANTIC


# ---------------------------------------------------------------------------
# SynonymExpansionTool
# ---------------------------------------------------------------------------


class TestSynonymExpansionTool:
    @pytest.mark.asyncio
    async def test_adds_new_terms(
        self, mock_llm, prompt_registry, prompt_renderer, tool_config, base_state
    ) -> None:
        mock_llm.set_default(
            json.dumps({"expanded_terms": ["vector search", "dense retrieval", "embedding search"]})
        )
        tool = SynonymExpansionTool(mock_llm, prompt_registry, prompt_renderer)
        result = await tool.run(base_state, tool_config)

        assert result.success is True
        assert "vector search" in base_state.expanded_terms
        assert result.metadata["num_new_terms"] == 3

    @pytest.mark.asyncio
    async def test_deduplicates_existing_terms(
        self, mock_llm, prompt_registry, prompt_renderer, tool_config, base_state
    ) -> None:
        base_state.expanded_terms = ["vector search"]
        mock_llm.set_default(
            json.dumps({"expanded_terms": ["vector search", "dense retrieval"]})
        )
        tool = SynonymExpansionTool(mock_llm, prompt_registry, prompt_renderer)
        await tool.run(base_state, tool_config)
        assert base_state.expanded_terms.count("vector search") == 1


# ---------------------------------------------------------------------------
# AcronymExpansionTool
# ---------------------------------------------------------------------------


class TestAcronymExpansionTool:
    @pytest.mark.asyncio
    async def test_expands_acronyms_in_query(
        self, mock_llm, prompt_registry, prompt_renderer, tool_config, base_state
    ) -> None:
        base_state.working_query = "How does RAG work with LLMs?"
        mock_llm.set_default(
            json.dumps({
                "expansions": {
                    "RAG": "Retrieval-Augmented Generation",
                    "LLMs": "Large Language Models",
                },
                "expanded_query": (
                    "How does Retrieval-Augmented Generation work with Large Language Models?"
                ),
            })
        )
        tool = AcronymExpansionTool(mock_llm, prompt_registry, prompt_renderer)
        result = await tool.run(base_state, tool_config)

        assert result.success is True
        assert "Retrieval-Augmented Generation" in base_state.working_query
        assert "Retrieval-Augmented Generation" in base_state.expanded_terms

    @pytest.mark.asyncio
    async def test_no_acronyms_leaves_query_unchanged(
        self, mock_llm, prompt_registry, prompt_renderer, tool_config, base_state
    ) -> None:
        original = base_state.working_query
        mock_llm.set_default(json.dumps({"expansions": {}, "expanded_query": ""}))
        tool = AcronymExpansionTool(mock_llm, prompt_registry, prompt_renderer)
        await tool.run(base_state, tool_config)
        assert base_state.working_query == original


# ---------------------------------------------------------------------------
# QueryExpansionTool (LLM-free)
# ---------------------------------------------------------------------------


class TestQueryExpansionTool:
    @pytest.mark.asyncio
    async def test_merges_semantic_queries_into_rewrites(
        self, tool_config, base_state
    ) -> None:
        base_state.semantic_queries = ["dense retrieval overview", "vector search intro"]
        base_state.rewritten_queries = ["What is RAG?"]

        tool = QueryExpansionTool()
        result = await tool.run(base_state, tool_config)

        assert result.success is True
        assert "dense retrieval overview" in base_state.rewritten_queries
        assert result.metadata["num_added"] == 2

    @pytest.mark.asyncio
    async def test_builds_term_enriched_variant(
        self, tool_config, base_state
    ) -> None:
        base_state.expanded_terms = ["vector search", "embedding"]
        tool = QueryExpansionTool()
        await tool.run(base_state, tool_config)
        # Should have added an enriched variant
        enriched = [q for q in base_state.rewritten_queries if "vector search" in q]
        assert len(enriched) >= 1

    @pytest.mark.asyncio
    async def test_no_duplicates_added(
        self, tool_config, base_state
    ) -> None:
        base_state.semantic_queries = ["existing query"]
        base_state.rewritten_queries = ["existing query"]  # already present

        tool = QueryExpansionTool()
        result = await tool.run(base_state, tool_config)
        assert base_state.rewritten_queries.count("existing query") == 1
