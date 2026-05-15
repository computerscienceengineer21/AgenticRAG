"""
DecompositionTool — breaks complex queries into independent sub-questions.

Responsibility:
  - Detect multi-hop / complex queries.
  - Produce ordered sub-questions.
  - Set state.decomposed_queries.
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


class _DecompositionResponse(BaseModel):
    decomposed_queries: list[str] = Field(default_factory=list)
    requires_decomposition: bool = False


class DecompositionTool(BaseTool):
    """
    Decomposes complex multi-hop queries into ordered sub-questions.

    Only produces output when the query genuinely requires decomposition.
    Simple queries are passed through unchanged.
    """

    name = "decomposition"
    description = "Decomposes complex queries into independent sub-questions."

    def __init__(
        self,
        llm_client: BaseLLMClient,
        prompt_registry: PromptRegistry,
        prompt_renderer: PromptRenderer,
        max_queries: int = 5,
        domain_context: str | None = None,
    ) -> None:
        self._llm = llm_client
        self._prompts = prompt_registry
        self._renderer = prompt_renderer
        self._max_queries = max_queries
        self._domain_context = domain_context

    async def execute(
        self,
        state: QueryTransformState,
        config: ToolConfig,
    ) -> ToolResult:
        max_q = config.model_extra.get("max_queries", self._max_queries)

        template = self._prompts.get("decomposition")
        prompt = self._renderer.render(
            template,
            variables={"query": state.working_query, "max_queries": max_q},
            domain_context=self._domain_context,
        )

        parsed: _DecompositionResponse = await self._llm.complete_structured(
            prompt=prompt,
            output_schema=_DecompositionResponse,
        )

        if parsed.requires_decomposition and parsed.decomposed_queries:
            sub_qs = parsed.decomposed_queries[:max_q]
            state.decomposed_queries.extend(sub_qs)
            state.record_transformation(
                tool_name=self.name,
                description=f"Decomposed into {len(sub_qs)} sub-questions",
                before=state.working_query,
                after=str(sub_qs),
            )
            state.add_reasoning(
                f"Query decomposed into {len(sub_qs)} sub-questions for multi-hop retrieval."
            )

        return ToolResult(
            tool_name=self.name,
            success=True,
            metadata={
                "requires_decomposition": parsed.requires_decomposition,
                "num_sub_queries": len(state.decomposed_queries),
            },
        )
