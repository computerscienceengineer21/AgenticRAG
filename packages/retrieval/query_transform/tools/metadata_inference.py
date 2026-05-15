"""
MetadataInferenceTool — infers vector-store metadata filters from the query.

Responsibility:
  - Analyse query + retrieval context to produce key-value metadata filters.
  - Merge results into state.metadata_filters (non-destructive).
  - Does NOT overwrite filters already set by TemporalConstraintTool.
"""

from __future__ import annotations

from typing import Any, Dict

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


class _MetadataResponse(BaseModel):
    metadata_filters: Dict[str, Any] = Field(default_factory=dict)


class MetadataInferenceTool(BaseTool):
    """
    Infers metadata filters for vector-store pre-filtering.

    Filters are merged into ``state.metadata_filters``.  Keys already
    present (e.g. temporal bounds set by TemporalConstraintTool) are
    preserved — this tool only adds new keys.
    """

    name = "metadata_inference"
    description = "Infers key-value metadata filters for vector-store retrieval."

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
        template = self._prompts.get("metadata_inference")
        prompt = self._renderer.render(
            template,
            variables={
                "query": state.working_query,
                "retrieval_context": state.retrieval_context or {},
            },
            domain_context=self._domain_context,
        )

        parsed: _MetadataResponse = await self._llm.complete_structured(
            prompt=prompt,
            output_schema=_MetadataResponse,
        )

        # Merge — do not overwrite existing keys
        new_filters: Dict[str, Any] = {}
        for k, v in parsed.metadata_filters.items():
            if k not in state.metadata_filters:
                state.metadata_filters[k] = v
                new_filters[k] = v

        if new_filters:
            state.record_transformation(
                tool_name=self.name,
                description=f"Inferred {len(new_filters)} metadata filter(s)",
                before="{}",
                after=str(new_filters),
                extra={"filters": new_filters},
            )

        return ToolResult(
            tool_name=self.name,
            success=True,
            metadata={"num_new_filters": len(new_filters), "filters": new_filters},
        )
