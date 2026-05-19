"""
RetrievalStrategyTool — selects the optimal retrieval strategy.

Responsibility:
  - Examine accumulated state (intent, entities, temporal, decomposition).
  - Select the best RetrievalStrategy from the configured set.
  - Set state.retrieval_strategy and update state.retriever_hints.
"""

from __future__ import annotations

from pydantic import BaseModel, Field

from packages.retrieval.query_transform.llm.base import BaseLLMClient
from packages.retrieval.query_transform.prompts.registry import PromptRegistry
from packages.retrieval.query_transform.prompts.renderer import PromptRenderer
from packages.retrieval.query_transform.schemas import (
    QueryTransformState,
    RetrievalStrategy,
    ToolConfig,
    ToolResult,
)
from packages.retrieval.query_transform.tools.base import BaseTool


class _StrategyResponse(BaseModel):
    retrieval_strategy: str = "hybrid"
    reasoning: str = ""
    top_k: int = Field(default=10, ge=1, le=200)
    use_mmr: bool = False
    fetch_parent_chunks: bool = False


class RetrievalStrategyTool(BaseTool):
    """
    Selects the optimal retrieval strategy based on accumulated state.

    The selection is LLM-driven and informed by:
      - Classified retrieval intent
      - Presence of entities / temporal constraints
      - Whether the query was decomposed
      - Available strategies from retrieval_context
    """

    name = "retrieval_strategy"
    description = "Selects the optimal retrieval strategy for downstream retrievers."

    def __init__(
        self,
        llm_client: BaseLLMClient,
        prompt_registry: PromptRegistry,
        prompt_renderer: PromptRenderer,
        default_strategy: RetrievalStrategy = RetrievalStrategy.HYBRID,
    ) -> None:
        self._llm = llm_client
        self._prompts = prompt_registry
        self._renderer = prompt_renderer
        self._default_strategy = default_strategy

    async def execute(
        self,
        state: QueryTransformState,
        config: ToolConfig,
    ) -> ToolResult:
        template = self._prompts.get("retrieval_strategy")
        prompt = self._renderer.render(
            template,
            variables={
                "query": state.working_query,
                "retrieval_intent": state.retrieval_intent.value,
                "has_entities": bool(state.extracted_entities),
                "has_temporal": state.temporal_constraint is not None,
                "is_decomposed": bool(state.decomposed_queries),
                "retrieval_context": state.retrieval_context or {},
            },
        )

        parsed: _StrategyResponse = await self._llm.complete_structured(
            prompt=prompt,
            output_schema=_StrategyResponse,
        )

        # Validate and fall back to default if unknown
        try:
            strategy = RetrievalStrategy(parsed.retrieval_strategy)
        except ValueError:
            strategy = self._default_strategy

        state.retrieval_strategy = strategy
        state.retriever_hints.top_k = parsed.top_k
        state.retriever_hints.use_mmr = parsed.use_mmr
        state.retriever_hints.fetch_parent_chunks = parsed.fetch_parent_chunks

        state.add_reasoning(
            f"Selected retrieval strategy '{strategy.value}': {parsed.reasoning}"
        )
        state.record_transformation(
            tool_name=self.name,
            description=f"Selected strategy: {strategy.value}",
            before=self._default_strategy.value,
            after=strategy.value,
            extra={"top_k": parsed.top_k, "use_mmr": parsed.use_mmr},
        )

        return ToolResult(
            tool_name=self.name,
            success=True,
            metadata={
                "strategy": strategy.value,
                "top_k": parsed.top_k,
                "use_mmr": parsed.use_mmr,
            },
        )
