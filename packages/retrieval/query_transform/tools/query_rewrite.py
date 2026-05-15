"""
QueryRewriteTool — generates semantically equivalent query rewrites.

Responsibility:
  - Produce N rewritten queries that preserve intent.
  - Set state.rewritten_queries and state.working_query (normalized form).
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


class _RewriteResponse(BaseModel):
    rewritten_queries: list[str] = Field(default_factory=list)
    normalized_query: str = ""


class QueryRewriteTool(BaseTool):
    """
    Generates semantically equivalent rewrites of the working query.

    Rewrites improve recall by covering different vocabulary while
    preserving the original retrieval intent.
    """

    name = "query_rewrite"
    description = "Generates semantically equivalent rewrites of the working query."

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
        """Generate rewrites and update state."""
        max_q = config.model_extra.get("max_queries", self._max_queries)

        template = self._prompts.get("query_rewrite")
        prompt = self._renderer.render(
            template,
            variables={
                "query": state.working_query,
                "max_queries": max_q,
                "conversation_history": [
                    m.model_dump() for m in state.conversation_history
                ],
            },
            domain_context=self._domain_context,
        )

        parsed: _RewriteResponse = await self._llm.complete_structured(
            prompt=prompt,
            output_schema=_RewriteResponse,
        )

        rewrites = parsed.rewritten_queries[:max_q]
        state.rewritten_queries.extend(rewrites)

        if parsed.normalized_query:
            before = state.working_query
            state.working_query = parsed.normalized_query
            state.record_transformation(
                tool_name=self.name,
                description="Normalized working query",
                before=before,
                after=state.working_query,
                extra={"rewrites": rewrites},
            )

        return ToolResult(
            tool_name=self.name,
            success=True,
            metadata={"num_rewrites": len(rewrites)},
        )
