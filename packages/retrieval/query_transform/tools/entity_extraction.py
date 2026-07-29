"""
EntityExtractionTool — extracts named entities, topics, and answer type.

Responsibility:
  - Extract named entities and key concepts.
  - Infer expected document types.
  - Classify expected answer type.
  - Set state.extracted_entities, inferred_topics, inferred_document_types,
    expected_answer_type.
"""

from __future__ import annotations

from pydantic import BaseModel, Field

from packages.retrieval.query_transform.llm.base import BaseLLMClient
from packages.retrieval.query_transform.prompts.registry import PromptRegistry
from packages.retrieval.query_transform.prompts.renderer import PromptRenderer
from packages.retrieval.query_transform.schemas import (
    AnswerType,
    QueryTransformState,
    RetrievalIntent,
    ToolConfig,
    ToolResult,
)
from packages.retrieval.query_transform.tools.base import BaseTool


class _EntityResponse(BaseModel):
    entities: list[str] = Field(default_factory=list)
    topics: list[str] = Field(default_factory=list)
    document_types: list[str] = Field(default_factory=list)
    expected_answer_type: str = "unknown"
    retrieval_intent: str = "unknown"


class EntityExtractionTool(BaseTool):
    """
    Extracts named entities, topics, document types, and expected answer type.

    Results are used by downstream tools (metadata inference, strategy
    selection) and surfaced in the final output.
    """

    name = "entity_extraction"
    description = "Extracts entities, topics, document types, and expected answer type."

    def __init__(
        self,
        llm_client: BaseLLMClient,
        prompt_registry: PromptRegistry,
        prompt_renderer: PromptRenderer,
        domain_context: str | None = None,
        ontology_terms: list[str] | None = None,
    ) -> None:
        self._llm = llm_client
        self._prompts = prompt_registry
        self._renderer = prompt_renderer
        self._domain_context = domain_context
        self._ontology_terms = ontology_terms or []

    async def execute(
        self,
        state: QueryTransformState,
        config: ToolConfig,
    ) -> ToolResult:
        template = self._prompts.get("entity_extraction")
        prompt = self._renderer.render(
            template,
            variables={
                "query": state.working_query,
                "conversation_history": [
                    m.model_dump() for m in state.conversation_history
                ],
            },
            domain_context=self._domain_context,
            ontology_terms=self._ontology_terms,
        )

        parsed: _EntityResponse = await self._llm.complete_structured(
            prompt=prompt,
            output_schema=_EntityResponse,
        )

        state.extracted_entities.extend(parsed.entities)
        state.inferred_topics.extend(parsed.topics)
        state.inferred_document_types.extend(parsed.document_types)

        try:
            state.expected_answer_type = AnswerType(parsed.expected_answer_type)
        except ValueError:
            state.expected_answer_type = AnswerType.UNKNOWN

        try:
            state.retrieval_intent = RetrievalIntent(parsed.retrieval_intent)
        except ValueError:
            state.retrieval_intent = RetrievalIntent.UNKNOWN

        state.record_transformation(
            tool_name=self.name,
            description="Extracted entities and classified answer type and retrieval intent",
            before=state.working_query,
            after=state.working_query,  # query unchanged
            extra={
                "entities": parsed.entities,
                "topics": parsed.topics,
                "answer_type": parsed.expected_answer_type,
                "retrieval_intent": parsed.retrieval_intent,
            },
        )

        return ToolResult(
            tool_name=self.name,
            success=True,
            metadata={
                "num_entities": len(parsed.entities),
                "num_topics": len(parsed.topics),
                "answer_type": parsed.expected_answer_type,
                "retrieval_intent": parsed.retrieval_intent,
            },
        )
