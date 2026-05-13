"""Agent capability definitions."""

from dataclasses import dataclass, field
from typing import Dict, List, Any


@dataclass
class AgentCapability:
    """
    Defines the capabilities of an agent.
    
    Capabilities describe what tasks an agent can perform,
    what constraints it operates under, and metadata about
    its functionality.
    
    Attributes:
        name: Capability name
        supported_tasks: List of task types this capability supports
        constraints: Operational constraints (e.g., rate limits, resource requirements)
        metadata: Additional capability metadata
    """

    name: str
    supported_tasks: List[str]
    constraints: Dict[str, Any] = field(default_factory=dict)
    metadata: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        """Validate capability after initialization."""
        if not self.name:
            raise ValueError("Capability name cannot be empty")
        if not self.supported_tasks:
            raise ValueError("Capability must support at least one task")

    def supports_task(self, task_type: str) -> bool:
        """
        Check if this capability supports a specific task type.
        
        Args:
            task_type: Task type to check
            
        Returns:
            True if task is supported
        """
        return task_type in self.supported_tasks

    def get_constraint(self, key: str, default: Any = None) -> Any:
        """
        Get a constraint value.
        
        Args:
            key: Constraint key
            default: Default value if key not found
            
        Returns:
            Constraint value or default
        """
        return self.constraints.get(key, default)

    def __repr__(self) -> str:
        """String representation."""
        return f"AgentCapability(name={self.name}, tasks={len(self.supported_tasks)})"
