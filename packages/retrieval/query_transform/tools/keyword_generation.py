"""
KeywordGenerationTool — generates BM25-style keyword queries.

Responsibility:
  - Extract important terms and generate keyword-optimised queries.
  - Set state.keyword_queries.
"""

from __future__ import annotations

from pydantic import BaseModel, Field

from packages.retrieval.query_transform.llm.base import BaseLLMClient
from packages.retrieval.query_transform.prompts.registry import PromptRegistry
from packages.retrieval.query_transform.prompts.renderer import PromptRenderer
from packages.retrieval.query_transform.schemas import (
    QueryTransformState,
    ToolConfig,
    ToolResult,
)
from packages.retrieval.query_transform.tools.base import BaseTool


class _KeywordResponse(BaseModel):
    keyword_queries: list[str] = Field(default_factory=list)


class KeywordGenerationTool(BaseTool):
    """Generates BM25-style keyword queries for sparse retrieval."""

    name = "keyword_generation"
    description = "Generates keyword-optimised queries for BM25/sparse retrieval."

    def __init__(
        self,
        llm_client: BaseLLMClient,
        prompt_registry: PromptRegistry,
        prompt_renderer: PromptRenderer,
        max_queries: int = 3,
        domain_context: str | None = None,
        ontology_terms: list[str] | None = None,
    ) -> None:
        self._llm = llm_client
        self._prompts = prompt_registry
        self._renderer = prompt_renderer
        self._max_queries = max_queries
        self._domain_context = domain_context
        self._ontology_terms = ontology_terms or []

    async def execute(
        self,
        state: QueryTransformState,
        config: ToolConfig,
    ) -> ToolResult:
        max_q = config.model_extra.get("max_queries", self._max_queries)

        template = self._prompts.get("keyword_generation")
        prompt = self._renderer.render(
            template,
            variables={
                "query": state.working_query,
                "max_queries": max_q,
            },
            domain_context=self._domain_context,
            ontology_terms=self._ontology_terms,
        )

        parsed: _KeywordResponse = await self._llm.complete_structured(
            prompt=prompt,
            output_schema=_KeywordResponse,
        )

        kw_queries = parsed.keyword_queries[:max_q]
        state.keyword_queries.extend(kw_queries)
        state.record_transformation(
            tool_name=self.name,
            description=f"Generated {len(kw_queries)} keyword queries",
            before=state.working_query,
            after=str(kw_queries),
        )

        return ToolResult(
            tool_name=self.name,
            success=True,
            metadata={"num_keyword_queries": len(kw_queries)},
        )
