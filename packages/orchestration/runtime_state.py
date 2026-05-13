"""Runtime state store for checkpointing and recovery."""

import structlog
from abc import ABC, abstractmethod
from typing import Any, Dict, Optional
from uuid import UUID

logger = structlog.get_logger(__name__)


class RuntimeStateStore(ABC):
    """
    Abstract base class for runtime state storage.
    
    Provides checkpointing and recovery capabilities for
    long-running workflows.
    
    Implementations can use:
    - Redis
    - PostgreSQL
    - S3
    - Local filesystem
    """

    @abstractmethod
    async def save_state(
        self,
        execution_id: UUID,
        state: Dict[str, Any],
    ) -> None:
        """
        Save execution state.
        
        Args:
            execution_id: Execution identifier
            state: State data to save
        """
        raise NotImplementedError

    @abstractmethod
    async def load_state(
        self,
        execution_id: UUID,
    ) -> Optional[Dict[str, Any]]:
        """
        Load execution state.
        
        Args:
            execution_id: Execution identifier
            
        Returns:
            State data or None if not found
        """
        raise NotImplementedError

    @abstractmethod
    async def checkpoint(
        self,
        execution_id: UUID,
        checkpoint_name: str,
        state: Dict[str, Any],
    ) -> None:
        """
        Create a named checkpoint.
        
        Args:
            execution_id: Execution identifier
            checkpoint_name: Checkpoint name
            state: State data to checkpoint
        """
        raise NotImplementedError

    @abstractmethod
    async def delete_state(
        self,
        execution_id: UUID,
    ) -> None:
        """
        Delete execution state.
        
        Args:
            execution_id: Execution identifier
        """
        raise NotImplementedError


class InMemoryStateStore(RuntimeStateStore):
    """
    In-memory state store for testing and development.
    
    Stores state in memory without persistence.
    """

    def __init__(self) -> None:
        """Initialize in-memory store."""
        self._states: Dict[UUID, Dict[str, Any]] = {}
        self._checkpoints: Dict[UUID, Dict[str, Dict[str, Any]]] = {}
        self.logger = logger.bind(store="in_memory")

    async def save_state(
        self,
        execution_id: UUID,
        state: Dict[str, Any],
    ) -> None:
        """Save execution state."""
        self._states[execution_id] = state
        self.logger.debug("state_saved", execution_id=execution_id)

    async def load_state(
        self,
        execution_id: UUID,
    ) -> Optional[Dict[str, Any]]:
        """Load execution state."""
        state = self._states.get(execution_id)
        self.logger.debug("state_loaded", execution_id=execution_id, found=state is not None)
        return state

    async def checkpoint(
        self,
        execution_id: UUID,
        checkpoint_name: str,
        state: Dict[str, Any],
    ) -> None:
        """Create a named checkpoint."""
        if execution_id not in self._checkpoints:
            self._checkpoints[execution_id] = {}
        
        self._checkpoints[execution_id][checkpoint_name] = state
        self.logger.debug(
            "checkpoint_created",
            execution_id=execution_id,
            checkpoint_name=checkpoint_name,
        )

    async def delete_state(
        self,
        execution_id: UUID,
    ) -> None:
        """Delete execution state."""
        self._states.pop(execution_id, None)
        self._checkpoints.pop(execution_id, None)
        self.logger.debug("state_deleted", execution_id=execution_id)

    async def get_checkpoint(
        self,
        execution_id: UUID,
        checkpoint_name: str,
    ) -> Optional[Dict[str, Any]]:
        """
        Get a named checkpoint.
        
        Args:
            execution_id: Execution identifier
            checkpoint_name: Checkpoint name
            
        Returns:
            Checkpoint data or None
        """
        checkpoints = self._checkpoints.get(execution_id, {})
        return checkpoints.get(checkpoint_name)

    def clear(self) -> None:
        """Clear all stored state."""
        self._states.clear()
        self._checkpoints.clear()
        self.logger.info("store_cleared")
