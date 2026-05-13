"""Shared type definitions and data transfer objects."""

from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from typing import Any, Dict, List, Optional
from uuid import UUID


class ExecutionStatus(str, Enum):
    """Execution status enumeration."""

    PENDING = "pending"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"


class ExecutionMode(str, Enum):
    """Execution mode enumeration."""

    SYNC = "sync"
    ASYNC = "async"
    STREAMING = "streaming"


@dataclass
class AgentInput:
    """
    Base input for agent execution.
    
    Attributes:
        data: Input data payload
        parameters: Execution parameters
        metadata: Additional metadata
    """

    data: Any
    parameters: Dict[str, Any] = field(default_factory=dict)
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class AgentResult:
    """
    Result from agent execution.
    
    Attributes:
        success: Whether execution was successful
        data: Result data
        error: Error message if failed
        metadata: Result metadata
        execution_time_ms: Execution time in milliseconds
    """

    success: bool
    data: Any
    error: Optional[str] = None
    metadata: Dict[str, Any] = field(default_factory=dict)
    execution_time_ms: Optional[float] = None


@dataclass
class Document:
    """
    Document representation.
    
    Attributes:
        id: Document identifier
        content: Document content
        metadata: Document metadata
        source: Document source
        created_at: Creation timestamp
    """

    id: str
    content: str
    metadata: Dict[str, Any] = field(default_factory=dict)
    source: Optional[str] = None
    created_at: datetime = field(default_factory=datetime.utcnow)


@dataclass
class Chunk:
    """
    Document chunk representation.
    
    Attributes:
        id: Chunk identifier
        content: Chunk content
        document_id: Parent document ID
        chunk_index: Index within document
        metadata: Chunk metadata
        embedding: Optional embedding vector
    """

    id: str
    content: str
    document_id: str
    chunk_index: int
    metadata: Dict[str, Any] = field(default_factory=dict)
    embedding: Optional[List[float]] = None


@dataclass
class Query:
    """
    Query representation.
    
    Attributes:
        id: Query identifier
        text: Query text
        parameters: Query parameters
        metadata: Query metadata
        created_at: Creation timestamp
    """

    id: str
    text: str
    parameters: Dict[str, Any] = field(default_factory=dict)
    metadata: Dict[str, Any] = field(default_factory=dict)
    created_at: datetime = field(default_factory=datetime.utcnow)


@dataclass
class RetrievalResult:
    """
    Retrieval result representation.
    
    Attributes:
        chunks: Retrieved chunks
        scores: Relevance scores
        metadata: Result metadata
    """

    chunks: List[Chunk]
    scores: List[float]
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class GenerationResult:
    """
    Generation result representation.
    
    Attributes:
        text: Generated text
        citations: Source citations
        metadata: Generation metadata
    """

    text: str
    citations: List[str] = field(default_factory=list)
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class EvaluationResult:
    """
    Evaluation result representation.
    
    Attributes:
        score: Evaluation score
        metrics: Detailed metrics
        feedback: Human feedback
        metadata: Evaluation metadata
    """

    score: float
    metrics: Dict[str, float] = field(default_factory=dict)
    feedback: Optional[str] = None
    metadata: Dict[str, Any] = field(default_factory=dict)
