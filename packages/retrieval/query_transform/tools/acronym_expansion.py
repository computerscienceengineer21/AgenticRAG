"""
AcronymExpansionTool — detects and expands acronyms / abbreviations.

Responsibility:
  - Identify acronyms in the working query.
  - Replace them with full forms to improve retrieval recall.
  - Update state.working_query and state.expanded_terms.
"""

from __future__ import annotations

from typing import Dict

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


class _AcronymResponse(BaseModel):
    expansions: Dict[str, str] = Field(default_factory=dict)
    expanded_query: str = ""


class AcronymExpansionTool(BaseTool):
    """
    Detects acronyms in the query and replaces them with full forms.

    If no acronyms are found the working query is left unchanged.
    All expansions are also added to ``state.expanded_terms``.
    """

    name = "acronym_expansion"
    description = "Detects and expands acronyms/abbreviations in the query."

    def __init__(
        self,
        llm_client: BaseLLMClient,
        prompt_registry: PromptRegistry,
        prompt_renderer: PromptRenderer,
        domain_context: str | None = None,
    ) -> None:
        self._llm = llm_client
        self._prompts = prompt_registry
        self._renderer = prompt_renderer
        self._domain_context = domain_context

    async def execute(
        self,
        state: QueryTransformState,
        config: ToolConfig,
    ) -> ToolResult:
        template = self._prompts.get("acronym_expansion")
        prompt = self._renderer.render(
            template,
            variables={"query": state.working_query},
            domain_context=self._domain_context,
        )

        parsed: _AcronymResponse = await self._llm.complete_structured(
            prompt=prompt,
            output_schema=_AcronymResponse,
        )

        if not parsed.expansions:
            return ToolResult(
                tool_name=self.name,
                success=True,
                metadata={"num_expansions": 0},
            )

        # Update working query if the LLM produced an expanded version
        if parsed.expanded_query and parsed.expanded_query != state.working_query:
            before = state.working_query
            state.working_query = parsed.expanded_query
            state.record_transformation(
                tool_name=self.name,
                description=f"Expanded {len(parsed.expansions)} acronym(s)",
                before=before,
                after=state.working_query,
                extra={"expansions": parsed.expansions},
            )

        # Add full forms to expanded_terms
        existing = set(state.expanded_terms)
        for full_form in parsed.expansions.values():
            if full_form not in existing:
                state.expanded_terms.append(full_form)

        return ToolResult(
            tool_name=self.name,
            success=True,
            metadata={"expansions": parsed.expansions},
        )
