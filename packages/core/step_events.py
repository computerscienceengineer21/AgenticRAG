"""Pipeline step events streamed to the UI.

The API layer installs an async callback at ``context.metadata["step_listener"]``
(see ``apps/api/routes/query.py``) which forwards each event as an SSE frame.
Anything that wants to show progress — the orchestrator's plan steps, the deep
research agent's hops — emits through this one function.

Lives in ``packages.core`` rather than in the orchestrator so that agents can
emit without importing the orchestrator (which would be circular).
"""

from __future__ import annotations

from typing import Any

from packages.core.context import ExecutionContext


async def emit_step_event(
    context: ExecutionContext | None,
    event: dict[str, Any],
) -> None:
    """Forward a pipeline step event to an optional listener.

    Streaming must never break business logic, so a missing listener is a no-op
    and any listener failure is swallowed (mirrors the tracing blocks elsewhere).

    Args:
        context: Execution context that may carry a ``step_listener``.
        event: Event payload; ``type`` is ``step_start`` or ``step_complete``.
    """
    if context is None:
        return
    listener = getattr(context, "metadata", {}).get("step_listener")
    if listener is None:
        return
    try:
        await listener(event)
    except Exception:
        pass
