"""Shared contracts between ingestion and query pipelines."""

from typing import Any, Protocol

from packages.core.context import ExecutionContext
from packages.shared.types import AgentResult, Query


class IngestionPipelineContract(Protocol):
    """Contract for an independently executable ingestion pipeline."""

    async def run(self, pdf_paths: list[str]) -> Any:
        """Run ingestion for the supplied PDF paths."""


class QueryPipelineContract(Protocol):
    """Contract for an independently executable query pipeline."""

    async def run(self, query: Query, context: ExecutionContext | None = None) -> AgentResult:
        """Run query processing and return an agent result."""
