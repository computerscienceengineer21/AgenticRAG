"""Execution context for tracking state across agent executions."""

from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Dict, Optional
from uuid import UUID, uuid4


@dataclass
class ExecutionContext:
    """
    Context object passed through agent execution pipeline.
    
    Maintains state, metadata, and execution history throughout
    the workflow execution.
    
    Attributes:
        execution_id: Unique execution identifier
        user_id: Optional user identifier
        session_id: Optional session identifier
        metadata: Arbitrary metadata
        created_at: Context creation timestamp
        parent_execution_id: Parent execution ID for nested executions
    """

    execution_id: UUID = field(default_factory=uuid4)
    user_id: Optional[str] = None
    session_id: Optional[str] = None
    metadata: Dict[str, Any] = field(default_factory=dict)
    created_at: datetime = field(default_factory=datetime.utcnow)
    parent_execution_id: Optional[UUID] = None

    def add_metadata(self, key: str, value: Any) -> None:
        """
        Add metadata to context.
        
        Args:
            key: Metadata key
            value: Metadata value
        """
        self.metadata[key] = value

    def get_metadata(self, key: str, default: Any = None) -> Any:
        """
        Get metadata value.
        
        Args:
            key: Metadata key
            default: Default value if key not found
            
        Returns:
            Metadata value or default
        """
        return self.metadata.get(key, default)

    def create_child_context(self) -> "ExecutionContext":
        """
        Create a child execution context.
        
        Returns:
            New ExecutionContext with this context as parent
        """
        return ExecutionContext(
            user_id=self.user_id,
            session_id=self.session_id,
            metadata=self.metadata.copy(),
            parent_execution_id=self.execution_id,
        )

    def __repr__(self) -> str:
        """String representation."""
        return f"ExecutionContext(id={self.execution_id}, user={self.user_id})"
