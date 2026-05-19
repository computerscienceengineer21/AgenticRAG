"""
SynonymExpansionTool — expands key terms with synonyms and related concepts.

Responsibility:
  - Generate synonyms and semantically related terms.
  - Append to state.expanded_terms (deduplicated).
  - Optionally enrich keyword queries with synonym variants.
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


class _SynonymResponse(BaseModel):
    expanded_terms: list[str] = Field(default_factory=list)


class SynonymExpansionTool(BaseTool):
    """
    Expands key query terms with synonyms and related concepts.

    Results are stored in ``state.expanded_terms`` and can be used by
    downstream keyword generation or retriever hint enrichment.
    """

    name = "synonym_expansion"
    description = "Expands key terms with synonyms and related concepts."

    def __init__(
        self,
        llm_client: BaseLLMClient,
        prompt_registry: PromptRegistry,
        prompt_renderer: PromptRenderer,
        ontology_terms: list[str] | None = None,
    ) -> None:
        self._llm = llm_client
        self._prompts = prompt_registry
        self._renderer = prompt_renderer
        self._ontology_terms = ontology_terms or []

    async def execute(
        self,
        state: QueryTransformState,
        config: ToolConfig,
    ) -> ToolResult:
        template = self._prompts.get("synonym_expansion")
        prompt = self._renderer.render(
            template,
            variables={"query": state.working_query},
            ontology_terms=self._ontology_terms,
        )

        parsed: _SynonymResponse = await self._llm.complete_structured(
            prompt=prompt,
            output_schema=_SynonymResponse,
        )

        # Deduplicate before extending
        existing = set(state.expanded_terms)
        new_terms = [t for t in parsed.expanded_terms if t not in existing]
        state.expanded_terms.extend(new_terms)

        if new_terms:
            state.record_transformation(
                tool_name=self.name,
                description=f"Added {len(new_terms)} synonym/related terms",
                before=str(list(existing)),
                after=str(state.expanded_terms),
            )

        return ToolResult(
            tool_name=self.name,
            success=True,
            metadata={"num_new_terms": len(new_terms)},
        )
