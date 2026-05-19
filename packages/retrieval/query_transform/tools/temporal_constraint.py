"""
TemporalConstraintTool — infers time-range filters from the query.

Responsibility:
  - Detect temporal language ("last year", "since 2022", "before Q3").
  - Produce a TemporalConstraint with ISO8601 bounds.
  - Set state.temporal_constraint.
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Optional

from pydantic import BaseModel, Field

from packages.retrieval.query_transform.llm.base import BaseLLMClient
from packages.retrieval.query_transform.prompts.registry import PromptRegistry
from packages.retrieval.query_transform.prompts.renderer import PromptRenderer
from packages.retrieval.query_transform.schemas import (
    QueryTransformState,
    TemporalConstraint,
    ToolConfig,
    ToolResult,
)
from packages.retrieval.query_transform.tools.base import BaseTool


class _TemporalResponse(BaseModel):
    has_temporal_constraint: bool = False
    after: Optional[str] = None   # ISO8601 or null
    before: Optional[str] = None  # ISO8601 or null
    relative_expression: Optional[str] = None


class TemporalConstraintTool(BaseTool):
    """
    Infers temporal constraints from the query and sets metadata filters.

    When a constraint is found, it is also added to ``state.metadata_filters``
    as ``{"date_after": ..., "date_before": ...}`` for vector store filtering.
    """

    name = "temporal_constraint"
    description = "Infers time-range constraints from temporal language in the query."

    def __init__(
        self,
        llm_client: BaseLLMClient,
        prompt_registry: PromptRegistry,
        prompt_renderer: PromptRenderer,
    ) -> None:
        self._llm = llm_client
        self._prompts = prompt_registry
        self._renderer = prompt_renderer

    async def execute(
        self,
        state: QueryTransformState,
        config: ToolConfig,
    ) -> ToolResult:
        current_date = datetime.now(tz=timezone.utc).strftime("%Y-%m-%d")

        template = self._prompts.get("temporal_constraint")
        prompt = self._renderer.render(
            template,
            variables={"query": state.working_query, "current_date": current_date},
        )

        parsed: _TemporalResponse = await self._llm.complete_structured(
            prompt=prompt,
            output_schema=_TemporalResponse,
        )

        if not parsed.has_temporal_constraint:
            return ToolResult(
                tool_name=self.name,
                success=True,
                metadata={"has_temporal_constraint": False},
            )

        # Parse ISO8601 strings safely
        def _parse_dt(s: Optional[str]) -> Optional[datetime]:
            if not s:
                return None
            try:
                return datetime.fromisoformat(s.replace("Z", "+00:00"))
            except ValueError:
                return None

        constraint = TemporalConstraint(
            after=_parse_dt(parsed.after),
            before=_parse_dt(parsed.before),
            relative_expression=parsed.relative_expression,
        )
        state.temporal_constraint = constraint

        # Propagate to metadata filters
        if constraint.after:
            state.metadata_filters["date_after"] = constraint.after.isoformat()
        if constraint.before:
            state.metadata_filters["date_before"] = constraint.before.isoformat()

        state.record_transformation(
            tool_name=self.name,
            description=f"Inferred temporal constraint: {parsed.relative_expression}",
            before=state.working_query,
            after=state.working_query,
            extra={"constraint": constraint.model_dump()},
        )

        return ToolResult(
            tool_name=self.name,
            success=True,
            metadata={
                "has_temporal_constraint": True,
                "expression": parsed.relative_expression,
            },
        )
