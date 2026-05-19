"""
SemanticExpansionTool — generates dense-retrieval-optimised queries.

Responsibility:
  - Produce embedding-friendly query variants.
  - Set state.semantic_queries.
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


class _SemanticResponse(BaseModel):
    semantic_queries: list[str] = Field(default_factory=list)


class SemanticExpansionTool(BaseTool):
    """Generates dense-retrieval-optimised semantic query variants."""

    name = "semantic_expansion"
    description = "Generates embedding-friendly query variants for dense retrieval."

    def __init__(
        self,
        llm_client: BaseLLMClient,
        prompt_registry: PromptRegistry,
        prompt_renderer: PromptRenderer,
        max_queries: int = 3,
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

        template = self._prompts.get("semantic_expansion")
        prompt = self._renderer.render(
            template,
            variables={"query": state.working_query, "max_queries": max_q},
            domain_context=self._domain_context,
        )

        parsed: _SemanticResponse = await self._llm.complete_structured(
            prompt=prompt,
            output_schema=_SemanticResponse,
        )

        sem_queries = parsed.semantic_queries[:max_q]
        state.semantic_queries.extend(sem_queries)
        state.record_transformation(
            tool_name=self.name,
            description=f"Generated {len(sem_queries)} semantic queries",
            before=state.working_query,
            after=str(sem_queries),
        )

        return ToolResult(
            tool_name=self.name,
            success=True,
            metadata={"num_semantic_queries": len(sem_queries)},
        )
