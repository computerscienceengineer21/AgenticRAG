"""Independent user query pipeline entrypoint."""

from packages.core.context import ExecutionContext
from packages.infrastructure.di_container import get_injector
from packages.orchestration.orchestrator import GlobalOrchestrator
from packages.shared.types import AgentResult, Query


class UserQueryPipeline:
    """Facade over orchestrator query execution preserving existing flow."""

    def __init__(self, orchestrator: GlobalOrchestrator | None = None) -> None:
        self._orchestrator = orchestrator or get_injector().get(GlobalOrchestrator)

    async def run(self, query: Query, context: ExecutionContext | None = None) -> AgentResult:
        """Execute query pipeline via existing orchestrator."""
        return await self._orchestrator.execute_query(query, context)
