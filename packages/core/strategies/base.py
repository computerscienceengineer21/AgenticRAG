"""Base strategy interface following the Strategy pattern."""

from abc import ABC, abstractmethod
from typing import Any, Dict, Generic, TypeVar

from packages.core.context import ExecutionContext

InputT = TypeVar("InputT")
OutputT = TypeVar("OutputT")


class Strategy(ABC, Generic[InputT, OutputT]):
    """
    Abstract base class for all strategies in the system.
    
    Strategies encapsulate algorithms that can be swapped at runtime.
    This follows the Strategy pattern to allow different implementations
    of the same interface.
    
    Examples:
        - Parsing strategies (PyPDF, Unstructured, OCR)
        - Chunking strategies (Fixed, Semantic, Hierarchical)
        - Retrieval strategies (Dense, Sparse, Hybrid)
        - Embedding strategies (OpenAI, BGE, Qwen)
    """

    def __init__(self, name: str, config: Dict[str, Any]) -> None:
        """
        Initialize the strategy.
        
        Args:
            name: Strategy name
            config: Strategy configuration
        """
        self.name = name
        self.config = config

    @abstractmethod
    async def execute(self, input_data: InputT, context: ExecutionContext) -> OutputT:
        """
        Execute the strategy.
        
        Args:
            input_data: Input data for the strategy
            context: Execution context
            
        Returns:
            Strategy output
            
        Raises:
            StrategyExecutionError: If execution fails
        """
        raise NotImplementedError("Concrete strategies must implement execute")

    async def validate_input(self, input_data: InputT) -> None:
        """
        Validate input data before execution.
        
        Args:
            input_data: Input to validate
            
        Raises:
            ValidationError: If validation fails
        """
        # Default implementation - can be overridden
        pass

    def get_config(self, key: str, default: Any = None) -> Any:
        """
        Get configuration value.
        
        Args:
            key: Configuration key
            default: Default value if key not found
            
        Returns:
            Configuration value or default
        """
        return self.config.get(key, default)

    def __repr__(self) -> str:
        """String representation."""
        return f"{self.__class__.__name__}(name={self.name})"
