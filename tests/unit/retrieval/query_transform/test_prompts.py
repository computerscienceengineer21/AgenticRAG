"""
Unit tests for PromptRegistry and PromptRenderer.
"""

from __future__ import annotations

import pytest

from packages.retrieval.query_transform.prompts.registry import PromptRegistry
from packages.retrieval.query_transform.prompts.renderer import PromptRenderer


class TestPromptRegistry:
    def test_default_prompts_registered(self) -> None:
        registry = PromptRegistry(version="v1")
        # All built-in tool prompts must be present
        for key in [
            "ambiguity_detection",
            "query_rewrite",
            "keyword_generation",
            "semantic_expansion",
            "decomposition",
            "entity_extraction",
            "temporal_constraint",
            "metadata_inference",
            "retrieval_strategy",
            "hyde",
            "synonym_expansion",
            "acronym_expansion",
        ]:
            template = registry.get(key)
            assert isinstance(template, str)
            assert len(template) > 10

    def test_get_missing_raises(self) -> None:
        registry = PromptRegistry()
        with pytest.raises(KeyError):
            registry.get("nonexistent_prompt")

    def test_register_custom_prompt(self) -> None:
        registry = PromptRegistry()
        registry.register("custom", "Hello {{ name }}")
        assert registry.get("custom") == "Hello {{ name }}"

    def test_override_takes_priority(self) -> None:
        registry = PromptRegistry()
        registry.set_overrides({"query_rewrite": "OVERRIDE TEMPLATE"})
        assert registry.get("query_rewrite") == "OVERRIDE TEMPLATE"

    def test_override_does_not_affect_other_prompts(self) -> None:
        registry = PromptRegistry()
        registry.set_overrides({"query_rewrite": "OVERRIDE"})
        # Other prompts should still return their defaults
        template = registry.get("keyword_generation")
        assert "OVERRIDE" not in template

    def test_list_prompts(self) -> None:
        registry = PromptRegistry()
        names = registry.list_prompts()
        assert "query_rewrite" in names
        assert "hyde" in names

    def test_versioned_registration(self) -> None:
        registry = PromptRegistry(version="v1")
        registry.register("my_prompt", "v2 template", version="v2")
        # Default version returns v1 default (not found → fallback)
        # v2 explicit lookup returns v2 template
        assert registry.get("my_prompt", version="v2") == "v2 template"


class TestPromptRenderer:
    def test_renders_simple_variable(self) -> None:
        renderer = PromptRenderer()
        result = renderer.render("Hello {{ name }}", {"name": "World"})
        assert result == "Hello World"

    def test_renders_list_variable(self) -> None:
        renderer = PromptRenderer()
        result = renderer.render(
            "{% for item in items %}{{ item }} {% endfor %}",
            {"items": ["a", "b", "c"]},
        )
        assert "a" in result
        assert "b" in result

    def test_injects_domain_context(self) -> None:
        renderer = PromptRenderer()
        result = renderer.render(
            "Domain: {{ domain_context }}",
            {},
            domain_context="enterprise software",
        )
        assert "enterprise software" in result

    def test_injects_ontology_terms(self) -> None:
        renderer = PromptRenderer()
        result = renderer.render(
            "Terms: {{ ontology_terms | join(', ') }}",
            {},
            ontology_terms=["RAG", "LLM", "vector store"],
        )
        assert "RAG" in result
        assert "LLM" in result

    def test_undefined_variable_renders_empty_non_strict(self) -> None:
        renderer = PromptRenderer(strict=False)
        result = renderer.render("Value: {{ undefined_var }}", {})
        assert "Value: " in result

    def test_tojson_filter_available(self) -> None:
        renderer = PromptRenderer()
        result = renderer.render(
            "{{ data | tojson }}",
            {"data": {"key": "value"}},
        )
        assert '"key"' in result
        assert '"value"' in result

    def test_renders_real_query_rewrite_template(self) -> None:
        registry = PromptRegistry()
        renderer = PromptRenderer(strict=False)
        template = registry.get("query_rewrite")
        result = renderer.render(
            template,
            {"query": "What is RAG?", "max_queries": 3},
            domain_context="NLP research",
        )
        assert "What is RAG?" in result
        assert "NLP research" in result
        assert "3" in result
