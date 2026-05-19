"""
AmbiguityDetectionTool — classifies query clarity and triggers rewriting.

Responsibility:
  - Score query ambiguity (0 = clear, 1 = ambiguous).
  - Provide a clarified interpretation.
  - Set state.ambiguity_score so downstream tools can react.
"""

from __future__ import annotations

from typing import Any, Dict, Optional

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


class _AmbiguityResponse(BaseModel):
    ambiguity_score: float = Field(ge=0.0, le=1.0)
    ambiguity_reasons: list[str] = Field(default_factory=list)
    clarified_query: str


class AmbiguityDetectionTool(BaseTool):
    """
    Detects query ambiguity and optionally clarifies the working query.

    If ``ambiguity_score >= config.ambiguity_threshold`` (default 0.6),
    the working query is replaced with the clarified version so that
    downstream tools operate on a cleaner input.
    """

    name = "ambiguity_detection"
    description = "Scores query ambiguity and clarifies the working query when needed."

    def __init__(
        self,
        llm_client: BaseLLMClient,
        prompt_registry: PromptRegistry,
        prompt_renderer: PromptRenderer,
        ambiguity_threshold: float = 0.6,
    ) -> None:
        self._llm = llm_client
        self._prompts = prompt_registry
        self._renderer = prompt_renderer
        self._threshold = ambiguity_threshold

    async def execute(
        self,
        state: QueryTransformState,
        config: ToolConfig,
    ) -> ToolResult:
        """Detect ambiguity and update state.ambiguity_score."""
        template = self._prompts.get("ambiguity_detection")
        prompt = self._renderer.render(
            template,
            variables={
                "query": state.working_query,
                "conversation_history": [
                    m.model_dump() for m in state.conversation_history
                ],
            },
        )

        parsed: _AmbiguityResponse = await self._llm.complete_structured(
            prompt=prompt,
            output_schema=_AmbiguityResponse,
        )

        state.ambiguity_score = parsed.ambiguity_score

        if parsed.ambiguity_score >= self._threshold and parsed.clarified_query:
            before = state.working_query
            state.working_query = parsed.clarified_query
            state.record_transformation(
                tool_name=self.name,
                description=f"Clarified ambiguous query (score={parsed.ambiguity_score:.2f})",
                before=before,
                after=state.working_query,
                extra={"reasons": parsed.ambiguity_reasons},
            )
            state.add_reasoning(
                f"Query was ambiguous ({parsed.ambiguity_score:.2f}); "
                f"clarified to: '{state.working_query}'"
            )

        return ToolResult(
            tool_name=self.name,
            success=True,
            metadata={
                "ambiguity_score": parsed.ambiguity_score,
                "reasons": parsed.ambiguity_reasons,
            },
        )
