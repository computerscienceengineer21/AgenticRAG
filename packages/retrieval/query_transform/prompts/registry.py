"""
Prompt registry — externalises all prompts from business logic.

Prompts are versioned, overridable at runtime, and support
Jinja2 template rendering with domain/ontology injection.

Design:
  - Prompts are stored as versioned strings keyed by (name, version).
  - The registry ships with sensible defaults for every built-in tool.
  - Callers can override any prompt via ``QueryTransformConfig.prompt_overrides``.
  - No prompt text lives in tool source files.
"""

from __future__ import annotations

from typing import Dict, Optional, Tuple


# ---------------------------------------------------------------------------
# Default prompt templates (Jinja2 syntax)
# ---------------------------------------------------------------------------

_DEFAULTS: Dict[str, str] = {
    # ---- Ambiguity detection ------------------------------------------------
    "ambiguity_detection": """\
You are an expert query analyst. Assess the ambiguity of the following user query.

Query: {{ query }}
{% if conversation_history %}
Recent conversation:
{% for msg in conversation_history[-3:] %}
{{ msg.role }}: {{ msg.content }}
{% endfor %}
{% endif %}
{% if domain_context %}
Domain context: {{ domain_context }}
{% endif %}

Return a JSON object with exactly these fields:
{
  "ambiguity_score": <float 0.0-1.0, where 0=perfectly clear, 1=completely ambiguous>,
  "ambiguity_reasons": [<list of strings explaining why it is ambiguous or depends on previous chat context>],
  "clarified_query": "<best single interpretation of the query>"
}
If the query depends on prior conversation, use that conversation to resolve references and produce the clarified query.
If the query is standalone, ignore irrelevant chat history.
Respond with JSON only.""",

    # ---- Query rewrite ------------------------------------------------------
    "query_rewrite": """\
You are an expert at rewriting search queries for maximum retrieval effectiveness.

Original query: {{ query }}
{% if conversation_history %}
Conversation context:
{% for msg in conversation_history[-3:] %}
{{ msg.role }}: {{ msg.content }}
{% endfor %}
{% endif %}
{% if domain_context %}
Domain: {{ domain_context }}
{% endif %}

Generate {{ max_queries }} semantically equivalent rewrites that:
- Resolve pronouns and references using conversation context
- Decide whether the query depends on prior chat turns before using that context
- Use precise, retrieval-friendly language
- Vary vocabulary to improve recall
- Preserve the original intent exactly

Return JSON:
{
  "rewritten_queries": ["<query1>", "<query2>", ...],
  "normalized_query": "<single best canonical form>"
}
For meta follow-up questions about earlier turns, rewrite them into a standalone query that preserves the user's real intent.
Respond with JSON only.""",

    # ---- Keyword generation -------------------------------------------------
    "keyword_generation": """\
You are a search expert. Generate BM25-style keyword queries for the following query.

Query: {{ query }}
{% if domain_context %}Domain: {{ domain_context }}{% endif %}
{% if ontology_terms %}
Known domain terms: {{ ontology_terms | join(", ") }}
{% endif %}

Generate {{ max_queries }} keyword queries using:
- Important nouns, verbs, and technical terms
- Boolean-style combinations where helpful
- Acronyms and their expansions

Return JSON:
{
  "keyword_queries": ["<kw_query1>", "<kw_query2>", ...]
}
Respond with JSON only.""",

    # ---- Semantic expansion -------------------------------------------------
    "semantic_expansion": """\
You are a semantic search expert. Generate dense-retrieval-optimised queries.

Query: {{ query }}
{% if domain_context %}Domain: {{ domain_context }}{% endif %}

Generate {{ max_queries }} queries optimised for embedding-based retrieval:
- Rephrase as declarative statements (HyDE-style)
- Include related concepts and synonyms
- Vary abstraction level (specific → general)

Return JSON:
{
  "semantic_queries": ["<sem_query1>", "<sem_query2>", ...]
}
Respond with JSON only.""",

    # ---- Decomposition ------------------------------------------------------
    "decomposition": """\
You are an expert at breaking complex questions into simpler sub-questions.

Query: {{ query }}
{% if domain_context %}Domain: {{ domain_context }}{% endif %}

Decompose this query into at most {{ max_queries }} independent sub-questions that:
- Each can be answered independently
- Together fully answer the original question
- Are ordered logically (earlier answers may inform later ones)

If the query is simple and does not need decomposition, return an empty list.

Return JSON:
{
  "decomposed_queries": ["<sub_q1>", "<sub_q2>", ...],
  "requires_decomposition": <true|false>
}
Respond with JSON only.""",

    # ---- Entity extraction --------------------------------------------------
    "entity_extraction": """\
Extract named entities and key concepts from the following query.

Query: {{ query }}
{% if conversation_history %}
Conversation context:
{% for msg in conversation_history[-3:] %}
{{ msg.role }}: {{ msg.content }}
{% endfor %}
{% endif %}
{% if domain_context %}Domain: {{ domain_context }}{% endif %}
{% if ontology_terms %}
Known domain terms: {{ ontology_terms | join(", ") }}
{% endif %}

Return JSON:
{
  "entities": ["<entity1>", "<entity2>", ...],
  "topics": ["<topic1>", "<topic2>", ...],
  "document_types": ["<type1>", ...],
  "expected_answer_type": "<short_fact|long_explanation|list|table|code|comparison|unknown>",
  "retrieval_intent": "<factual|conceptual|procedural|comparative|temporal|navigational|analytical|unknown>"
}
Use conversation context only when the current query refers back to it.
Respond with JSON only.""",

    # ---- Temporal constraint ------------------------------------------------
    "temporal_constraint": """\
Identify any temporal constraints in the following query.

Query: {{ query }}
Current date: {{ current_date }}

Return JSON:
{
  "has_temporal_constraint": <true|false>,
  "after": "<ISO8601 datetime or null>",
  "before": "<ISO8601 datetime or null>",
  "relative_expression": "<human-readable expression or null>"
}
Respond with JSON only.""",

    # ---- Metadata inference -------------------------------------------------
    "metadata_inference": """\
Infer metadata filters for vector store retrieval from the following query.

Query: {{ query }}
{% if retrieval_context %}
Available metadata fields: {{ retrieval_context | tojson }}
{% endif %}
{% if domain_context %}Domain: {{ domain_context }}{% endif %}

Return a JSON object of key-value metadata filters.
Only include filters you are confident about.
Example: {"source": "official_docs", "language": "en", "category": "tutorial"}

Return JSON:
{
  "metadata_filters": { <key>: <value>, ... }
}
Respond with JSON only.""",

    # ---- Retrieval strategy selection ---------------------------------------
    "retrieval_strategy": """\
Select the optimal retrieval strategy for the following query.

Query: {{ query }}
Retrieval intent: {{ retrieval_intent }}
Has entities: {{ has_entities }}
Has temporal constraint: {{ has_temporal }}
Is decomposed: {{ is_decomposed }}
{% if retrieval_context %}
Available strategies: {{ retrieval_context.get("available_strategies", []) | join(", ") }}
{% endif %}

Available strategies:
- keyword: BM25/TF-IDF, best for exact term matching
- semantic: dense vector search, best for conceptual queries
- hybrid: combines keyword + semantic (default for most queries)
- graph: knowledge graph traversal, best for relationship queries
- metadata_first: filter by metadata then rank, best for structured data
- hierarchical: parent-child chunk retrieval
- parent_child: retrieve parent context for matched child chunks
- multi_hop: multi-step reasoning across documents
- recursive_decomposition: recursively decompose and retrieve

Return JSON:
{
  "retrieval_strategy": "<strategy_name>",
  "reasoning": "<one sentence explanation>",
  "top_k": <integer 5-50>,
  "use_mmr": <true|false>,
  "fetch_parent_chunks": <true|false>
}
Respond with JSON only.""",

    # ---- HyDE ---------------------------------------------------------------
    "hyde": """\
Generate a hypothetical document that would perfectly answer the following query.
This document will be embedded and used for dense retrieval.

Query: {{ query }}
{% if domain_context %}Domain: {{ domain_context }}{% endif %}

Write a concise, factual passage (2-4 sentences) as if it were the ideal retrieved document.
Do NOT say "I don't know" — generate a plausible answer.

Return JSON:
{
  "hypothetical_document": "<passage text>"
}
Respond with JSON only.""",

    # ---- Synonym expansion --------------------------------------------------
    "synonym_expansion": """\
Generate synonyms and related terms for key concepts in the following query.

Query: {{ query }}
{% if ontology_terms %}
Domain ontology: {{ ontology_terms | join(", ") }}
{% endif %}

Return JSON:
{
  "expanded_terms": ["<term1>", "<term2>", ...]
}
Respond with JSON only.""",

    # ---- Grounded retrieval planning ----------------------------------------
    # The only prompt in this registry that sees real corpus content. Every other
    # tool reasons about the wording of the question; this one reasons about
    # whether the corpus can answer it and what it would take.
    "retrieval_planning": """\
You plan how to answer a question from a private document corpus. You do not answer
it. You decide what to look up, in what order, and how the finished answer should be
presented.

QUESTION:
{{ query }}
{% if conversation_history %}
CONVERSATION SO FAR:
{% for msg in conversation_history[-3:] %}
{{ msg.role }}: {{ msg.content }}
{% endfor %}
{% endif %}
{% if domain_context %}
DOMAIN: {{ domain_context }}
{% endif %}

WHAT A SAMPLE OF THE CORPUS ACTUALLY CONTAINS:
{{ evidence_digest }}

Choose an approach:
- "single_pass": the sampled passages already look sufficient; one ordinary retrieval
  will do. Prefer this. Most questions do not need more.
- "table_first": the answer is a computation over one of the tables listed above —
  a total, an average, a maximum, a count, or a lookup in a table too large to read.
- "multi_step": the answer depends on facts that must be looked up separately, where
  a later lookup needs the result of an earlier one.
- "deep": the question is genuinely open-ended and needs repeated searching and
  reassessment.

Rules for steps:
- At most {{ max_steps }} steps. Fewer is better.
- Every "question" must be self-contained — answerable without reading the others.
- Use "depends_on" only when a step genuinely needs an earlier step's result.
- For a "table_query" step, "table_id" MUST be copied exactly from the list above.
  Never invent a table_id. If no listed table fits, do not use a table_query step.
- "table_intent" says what to compute ("total fee per region for FY25"). It is not
  SQL, and it is never the answer.
- Plan what to FIND. Never state a figure, a total, or a conclusion yourself.

Rules for presentation — set "eligible": true only when the answer will contain
structured data worth showing visually, and the steps above actually gather it:
- kpi_row: a small set of headline figures
- comparison: two or more named things compared on the same attributes
- trend: one measure over time
- breakdown: parts of a whole
- timeline: dated events in order
Otherwise use "prose" with "eligible": false. Prose is the right answer for most
questions, and a chart built from one number is worse than a sentence.

Return JSON only:
{
  "approach": "single_pass" | "table_first" | "multi_step" | "deep",
  "reasoning": "<one or two sentences>",
  "answer_contract": "<what the finished answer must contain>",
  "max_hops": <integer 1-5>,
  "steps": [
    {
      "id": "s1",
      "kind": "retrieve" | "table_query" | "derive",
      "question": "<self-contained question>",
      "reason": "<why this is needed>",
      "depends_on": [],
      "table_id": "<only for table_query, copied from above>",
      "table_intent": "<only for table_query>"
    }
  ],
  "presentation": {
    "eligible": <true|false>,
    "layout": "prose" | "kpi_row" | "comparison" | "trend" | "breakdown" | "timeline",
    "requested_blocks": ["kpi", "bar", "line", "table", "comparison", "timeline"],
    "rationale": "<one sentence>"
  }
}
Respond with JSON only.""",

    # ---- Acronym expansion --------------------------------------------------
    "acronym_expansion": """\
Identify and expand any acronyms or abbreviations in the following query.

Query: {{ query }}
{% if domain_context %}Domain: {{ domain_context }}{% endif %}

Return JSON:
{
  "expansions": {"<ACRONYM>": "<full form>", ...},
  "expanded_query": "<query with acronyms replaced by full forms>"
}
Respond with JSON only.""",
}


class PromptRegistry:
    """
    Versioned prompt registry.

    Prompts are stored as ``(name, version) → template_string``.
    The ``get()`` method returns the template, applying any runtime
    overrides from ``QueryTransformConfig.prompt_overrides``.
    """

    def __init__(self, version: str = "v1") -> None:
        self._version = version
        self._store: Dict[Tuple[str, str], str] = {}
        self._overrides: Dict[str, str] = {}

        # Register all defaults under the current version
        for name, template in _DEFAULTS.items():
            self.register(name, template, version=version)

    def register(self, name: str, template: str, version: Optional[str] = None) -> None:
        """
        Register a prompt template.

        Args:
            name:     Prompt key (e.g. ``"query_rewrite"``).
            template: Jinja2 template string.
            version:  Version tag; defaults to the registry's default version.
        """
        v = version or self._version
        self._store[(name, v)] = template

    def set_overrides(self, overrides: Dict[str, str]) -> None:
        """
        Apply runtime overrides from config.

        Args:
            overrides: Map of prompt_name → template_string.
        """
        self._overrides = overrides

    def get(self, name: str, version: Optional[str] = None) -> str:
        """
        Retrieve a prompt template.

        Checks overrides first, then versioned store, then falls back
        to the default version.

        Args:
            name:    Prompt key.
            version: Optional version override.

        Returns:
            Template string.

        Raises:
            KeyError: If the prompt is not found.
        """
        # Runtime override takes highest priority
        if name in self._overrides:
            return self._overrides[name]

        v = version or self._version
        key = (name, v)
        if key in self._store:
            return self._store[key]

        # Fallback: any version
        for (n, _), template in self._store.items():
            if n == name:
                return template

        raise KeyError(f"Prompt '{name}' (version={v}) not found in registry.")

    def list_prompts(self) -> list[str]:
        """Return all registered prompt names."""
        return list({name for name, _ in self._store})
