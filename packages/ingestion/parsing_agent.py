"""Parsing agent as a pure parser executor.

This agent executes the parser strategy assigned by the planner/orchestrator.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Union

from opentelemetry import trace
from packages.core.agents.base import BaseAgent
from packages.core.agents.capability import AgentCapability
from packages.core.context import ExecutionContext
from packages.core.metrics import MetricsCollector
from packages.core.registry import StrategyRegistry, ToolRegistry
from packages.observability.attributes import SpanAttributes
from packages.observability.decorators import trace_agent, trace_ingestion
from packages.shared.types import AgentInput, AgentResult, Document


class ParsingAgent(BaseAgent):
    """Executes an assigned parsing strategy from the registry."""

    def __init__(
        self,
        strategy_registry: StrategyRegistry,
        tool_registry: ToolRegistry,
        metrics_collector: Optional[MetricsCollector] = None,
    ) -> None:
        capabilities = [
            AgentCapability(
                name="document_parsing",
                supported_tasks=["execute_parser_strategy"],
            )
        ]
        super().__init__(
            name="ParsingAgent",
            capabilities=capabilities,
            tool_registry=tool_registry,
            metrics_collector=metrics_collector,
        )
        self.strategy_registry = strategy_registry

    @staticmethod
    def _normalize_inputs(data: Union[List[Document], Document]) -> List[Document]:
        if isinstance(data, Document):
            return [data]
        if isinstance(data, list) and data and all(isinstance(d, Document) for d in data):
            return data
        raise ValueError("Parsing input must be a Document or non-empty List[Document]")

    @staticmethod
    def _resolve_source_path(doc: Document) -> str:
        path = doc.source or (doc.metadata.get("path") if isinstance(doc.metadata, dict) else None)
        if not path or not str(path).strip():
            raise ValueError("Each Document must set `source` or metadata['path']")
        return str(path)

    @staticmethod
    def _set_span_attr(key: str, value: Any) -> None:
        span = trace.get_current_span()
        if span and span.is_recording():
            span.set_attribute(key, value)

    @trace_agent(name="ParsingAgent")
    async def _execute_internal(
        self,
        input_data: AgentInput,
        context: ExecutionContext,
        tool: Optional[Any],
    ) -> AgentResult:
        strategy_name = input_data.parameters.get("strategy")
        if not isinstance(strategy_name, str) or not strategy_name.strip():
            return AgentResult(
                success=False,
                data=None,
                error="Planner must provide parsing strategy in parameters['strategy']",
            )

        try:
            strategy_class = self.strategy_registry.get_strategy("parsing", strategy_name)
        except KeyError:
            return AgentResult(
                success=False,
                data=None,
                error=f"Parsing strategy '{strategy_name}' not found in registry",
            )

        documents = self._normalize_inputs(input_data.data)
        strategy_config: Dict[str, Any] = {**input_data.parameters}
        strategy_config.pop("strategy", None)
        strategy = strategy_class(config=strategy_config)
        self._set_span_attr(SpanAttributes.INGESTION_EXECUTOR, "ParsingAgent")
        self._set_span_attr(SpanAttributes.INGESTION_EXECUTED_STRATEGY, strategy_name)
        self._set_span_attr(SpanAttributes.INGESTION_PARSER_STRATEGY, strategy_name)
        if input_data.metadata.get("step_id"):
            self._set_span_attr(SpanAttributes.PLAN_ID, str(input_data.metadata.get("plan_id", "")))
            self._set_span_attr(SpanAttributes.PLAN_STEP_NAME, str(input_data.metadata.get("step_id", "")))
            self._set_span_attr(SpanAttributes.PLAN_STEP_AGENT, str(input_data.metadata.get("step_agent", "")))

        parsed_documents: List[Document] = []
        for doc in documents:
            try:
                source_path = self._resolve_source_path(doc)
                output_docs = await strategy.execute(source_path, context)
            except Exception as e:  # pragma: no cover - strategy-specific execution errors
                return AgentResult(success=False, data=None, error=str(e))

            for out in output_docs:
                out.id = doc.id
                out.metadata = {
                    **dict(doc.metadata or {}),
                    **dict(out.metadata or {}),
                }
                out.metadata.setdefault("resolved_parser_registry_key", strategy_name)
                out.metadata.setdefault("parser_executor", "ParsingAgent")
            parsed_documents.extend(output_docs)

        return AgentResult(
            success=True,
            data=parsed_documents,
            metadata={
                "strategy": strategy_name,
                "num_documents": len(parsed_documents),
                "num_inputs": len(documents),
            },
        )

    @trace_ingestion()
    async def parse(
        self,
        documents: List[Document],
        strategy: str,
        context: Optional[ExecutionContext] = None,
        **kwargs: Any,
    ) -> List[Document]:
        context = context or ExecutionContext()
        params: Dict[str, Any] = {"strategy": strategy, **kwargs}
        result = await self.execute(AgentInput(data=documents, parameters=params), context)
        if not result.success:
            raise RuntimeError(f"Parsing failed: {result.error}")
        return result.data
