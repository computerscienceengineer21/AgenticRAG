"""
Class-level agent instrumentation.

Automatically wraps all BaseAgent subclasses to provide consistent
observability without requiring manual decorators on every agent.
"""

from __future__ import annotations

import functools
import inspect
from typing import Any, Type

from packages.core.agents.base import BaseAgent
from packages.observability.decorators import trace_agent


def instrument_agents() -> None:
    """
    Apply instrumentation to the BaseAgent class.
    
    This monkey-patches BaseAgent.execute to ensure all agent
    executions are traced, even if the concrete class doesn't
    use the @trace_agent decorator.
    """
    if hasattr(BaseAgent, "_is_instrumented"):
        return

    original_execute = BaseAgent.execute

    @functools.wraps(original_execute)
    async def instrumented_execute(self: BaseAgent, *args: Any, **kwargs: Any) -> Any:
        # We use trace_agent as a functional wrapper here
        # It expects the agent name and other options
        decorator = trace_agent(name=self.name)
        wrapped_execute = decorator(original_execute)
        return await wrapped_execute(self, *args, **kwargs)

    BaseAgent.execute = instrumented_execute  # type: ignore
    BaseAgent._is_instrumented = True  # type: ignore


def instrument_agent_class(cls: Type[BaseAgent]) -> Type[BaseAgent]:
    """
    Decorator to manually instrument a specific agent class.
    
    Useful if global instrumentation via instrument_agents() 
    is not desired.
    """
    if not issubclass(cls, BaseAgent):
        raise TypeError(f"Class {cls.__name__} must be a subclass of BaseAgent")

    # Wrap the _execute_internal method
    if hasattr(cls, "_execute_internal"):
        cls._execute_internal = trace_agent()(cls._execute_internal)  # type: ignore

    return cls
