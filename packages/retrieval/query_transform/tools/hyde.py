"""
HyDETool — Hypothetical Document Embeddings.

Responsibility:
  - Generate a short hypothetical passage that would answer the query.
  - This passage is embedded instead of (or alongside) the raw query,
    improving dense retrieval recall for factual questions.
  - Set state.hypothetical_document.
"""

from __future__ import annotations

from pydantic import BaseModel

from packages.retrieval.query_transform.llm.base import BaseLLMClient
from packages.retrieval.query_transform.prompts.registry import PromptRegistry
from packages.retrieval.query_transform.prompts.renderer import PromptRenderer
from packages.retrieval.query_transform.schemas import (
    QueryTransformState,
    ToolConfig,
    ToolResult,
)
from packages.retrieval.query_transform.tools.base import BaseTool


class _HyDEResponse(BaseModel):
    hypothetical_document: str = ""


class HyDETool(BaseTool):
    """
    Generates a hypothetical answer document for HyDE-style dense retrieval.

    The generated passage is stored in ``state.hypothetical_document`` and
    surfaced in the output for the embedding layer to use.
    """

    name = "hyde"
    description = "Generates a hypothetical answer document for HyDE dense retrieval."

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
        template = self._prompts.get("hyde")
        prompt = self._renderer.render(
            template,
            variables={"query": state.working_query},
            domain_context=self._domain_context,
        )

        parsed: _HyDEResponse = await self._llm.complete_structured(
            prompt=prompt,
            output_schema=_HyDEResponse,
        )

        if parsed.hypothetical_document:
            state.hypothetical_document = parsed.hypothetical_document
            state.record_transformation(
                tool_name=self.name,
                description="Generated hypothetical document for HyDE",
                before=state.working_query,
                after=f"[HyDE doc: {len(parsed.hypothetical_document)} chars]",
            )

        return ToolResult(
            tool_name=self.name,
            success=True,
            metadata={"doc_length": len(parsed.hypothetical_document)},
        )
