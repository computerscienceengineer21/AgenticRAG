"""Workflow context for maintaining state across execution."""

from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Dict, List, Optional
from uuid import UUID, uuid4

from packages.shared.types import Document, Query


@dataclass
class WorkflowContext:
    """
    Context object for workflow execution.
    
    Maintains state, documents, metadata, and execution history
    throughout the workflow lifecycle.
    
    Attributes:
        workflow_id: Unique workflow identifier
        query: User query
        documents: Documents in context
        metadata: Workflow metadata
        user_preferences: User preferences
        execution_history: History of execution steps
        created_at: Context creation timestamp
        updated_at: Last update timestamp
    """

    workflow_id: UUID = field(default_factory=uuid4)
    query: Optional[Query] = None
    documents: List[Document] = field(default_factory=list)
    metadata: Dict[str, Any] = field(default_factory=dict)
    user_preferences: Dict[str, Any] = field(default_factory=dict)
    execution_history: List[Dict[str, Any]] = field(default_factory=list)
    created_at: datetime = field(default_factory=datetime.utcnow)
    updated_at: datetime = field(default_factory=datetime.utcnow)

    def add_document(self, document: Document) -> None:
        """
        Add a document to the context.
        
        Args:
            document: Document to add
        """
        self.documents.append(document)
        self.updated_at = datetime.utcnow()

    def add_execution_step(self, step: Dict[str, Any]) -> None:
        """
        Add an execution step to history.
        
        Args:
            step: Execution step details
        """
        step["timestamp"] = datetime.utcnow()
        self.execution_history.append(step)
        self.updated_at = datetime.utcnow()

    def set_query(self, query: Query) -> None:
        """
        Set the workflow query.
        
        Args:
            query: Query object
        """
        self.query = query
        self.updated_at = datetime.utcnow()

    def get_preference(self, key: str, default: Any = None) -> Any:
        """
        Get a user preference.
        
        Args:
            key: Preference key
            default: Default value if not found
            
        Returns:
            Preference value or default
        """
        return self.user_preferences.get(key, default)

    def set_preference(self, key: str, value: Any) -> None:
        """
        Set a user preference.
        
        Args:
            key: Preference key
            value: Preference value
        """
        self.user_preferences[key] = value
        self.updated_at = datetime.utcnow()

    def get_metadata(self, key: str, default: Any = None) -> Any:
        """
        Get metadata value.
        
        Args:
            key: Metadata key
            default: Default value if not found
            
        Returns:
            Metadata value or default
        """
        return self.metadata.get(key, default)

    def set_metadata(self, key: str, value: Any) -> None:
        """
        Set metadata value.
        
        Args:
            key: Metadata key
            value: Metadata value
        """
        self.metadata[key] = value
        self.updated_at = datetime.utcnow()

    def __repr__(self) -> str:
        """String representation."""
        return f"WorkflowContext(id={self.workflow_id}, docs={len(self.documents)})"
