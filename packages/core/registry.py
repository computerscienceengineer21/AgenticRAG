"""Registry pattern implementations for managing strategies, tools, and plugins."""

import structlog
from abc import ABC, abstractmethod
from typing import Any, Dict, Generic, List, Optional, Type, TypeVar

logger = structlog.get_logger(__name__)

T = TypeVar("T")


class Registry(ABC, Generic[T]):
    """
    Abstract base class for registries.
    
    Registries manage collections of components (strategies, tools, plugins)
    and provide lookup, registration, and discovery functionality.
    """

    def __init__(self, name: str) -> None:
        """
        Initialize registry.
        
        Args:
            name: Registry name
        """
        self.name = name
        self._items: Dict[str, T] = {}
        self.logger = logger.bind(registry=name)

    def register(self, key: str, item: T, override: bool = False) -> None:
        """
        Register an item in the registry.
        
        Args:
            key: Unique key for the item
            item: Item to register
            override: Whether to override existing item
            
        Raises:
            ValueError: If key already exists and override is False
        """
        if key in self._items and not override:
            raise ValueError(f"Item with key '{key}' already registered in {self.name}")
            
        self._items[key] = item
        self.logger.info("item_registered", key=key, override=override)

    def unregister(self, key: str) -> None:
        """
        Unregister an item from the registry.
        
        Args:
            key: Key of item to unregister
            
        Raises:
            KeyError: If key not found
        """
        if key not in self._items:
            raise KeyError(f"Item with key '{key}' not found in {self.name}")
            
        del self._items[key]
        self.logger.info("item_unregistered", key=key)

    def get(self, key: str) -> T:
        """
        Get an item from the registry.
        
        Args:
            key: Item key
            
        Returns:
            Registered item
            
        Raises:
            KeyError: If key not found
        """
        if key not in self._items:
            raise KeyError(f"Item with key '{key}' not found in {self.name}")
        return self._items[key]

    def get_optional(self, key: str) -> Optional[T]:
        """
        Get an item from the registry, returning None if not found.
        
        Args:
            key: Item key
            
        Returns:
            Registered item or None
        """
        return self._items.get(key)

    def list_keys(self) -> List[str]:
        """
        List all registered keys.
        
        Returns:
            List of registered keys
        """
        return list(self._items.keys())

    def list_items(self) -> List[T]:
        """
        List all registered items.
        
        Returns:
            List of registered items
        """
        return list(self._items.values())

    def contains(self, key: str) -> bool:
        """
        Check if key is registered.
        
        Args:
            key: Key to check
            
        Returns:
            True if key is registered
        """
        return key in self._items

    def clear(self) -> None:
        """Clear all registered items."""
        self._items.clear()
        self.logger.info("registry_cleared")

    def __len__(self) -> int:
        """Get number of registered items."""
        return len(self._items)

    def __repr__(self) -> str:
        """String representation."""
        return f"{self.__class__.__name__}(name={self.name}, items={len(self._items)})"


class ToolRegistry(Registry[Any]):
    """
    Registry for agent tools.
    
    Manages registration and lookup of tools that agents can use.
    """

    def __init__(self) -> None:
        """Initialize tool registry."""
        super().__init__("ToolRegistry")

    def register_tool(self, tool: Any) -> None:
        """
        Register a tool.
        
        Args:
            tool: Tool to register (must have 'name' attribute)
        """
        if not hasattr(tool, "name"):
            raise ValueError("Tool must have a 'name' attribute")
        self.register(tool.name, tool)

    def get_tool(self, name: str) -> Any:
        """
        Get a tool by name.
        
        Args:
            name: Tool name
            
        Returns:
            Tool instance
        """
        return self.get(name)

    def list_tools(self) -> List[str]:
        """
        List all registered tool names.
        
        Returns:
            List of tool names
        """
        return self.list_keys()


class StrategyRegistry(Registry[Type[Any]]):
    """
    Registry for strategy classes.
    
    Manages registration and lookup of strategy implementations.
    Strategies are registered by type (parsing, chunking, retrieval, etc.)
    and name.
    """

    def __init__(self) -> None:
        """Initialize strategy registry."""
        super().__init__("StrategyRegistry")
        self._strategies_by_type: Dict[str, Dict[str, Type[Any]]] = {}

    def register_strategy(
        self,
        strategy_type: str,
        strategy_name: str,
        strategy_class: Type[Any],
        override: bool = False,
    ) -> None:
        """
        Register a strategy.
        
        Args:
            strategy_type: Type of strategy (e.g., 'parsing', 'chunking')
            strategy_name: Name of the strategy
            strategy_class: Strategy class
            override: Whether to override existing strategy
        """
        if strategy_type not in self._strategies_by_type:
            self._strategies_by_type[strategy_type] = {}
            
        if strategy_name in self._strategies_by_type[strategy_type] and not override:
            raise ValueError(
                f"Strategy '{strategy_name}' of type '{strategy_type}' already registered"
            )
            
        self._strategies_by_type[strategy_type][strategy_name] = strategy_class
        
        # Also register in main registry with composite key
        key = f"{strategy_type}.{strategy_name}"
        self.register(key, strategy_class, override=override)
        
        self.logger.info(
            "strategy_registered",
            strategy_type=strategy_type,
            strategy_name=strategy_name,
        )

    def get_strategy(self, strategy_type: str, strategy_name: str) -> Type[Any]:
        """
        Get a strategy class.
        
        Args:
            strategy_type: Type of strategy
            strategy_name: Name of the strategy
            
        Returns:
            Strategy class
            
        Raises:
            KeyError: If strategy not found
        """
        if strategy_type not in self._strategies_by_type:
            raise KeyError(f"No strategies registered for type '{strategy_type}'")
            
        if strategy_name not in self._strategies_by_type[strategy_type]:
            raise KeyError(
                f"Strategy '{strategy_name}' not found for type '{strategy_type}'"
            )
            
        return self._strategies_by_type[strategy_type][strategy_name]

    def list_strategy_types(self) -> List[str]:
        """
        List all strategy types.
        
        Returns:
            List of strategy types
        """
        return list(self._strategies_by_type.keys())

    def list_strategies_for_type(self, strategy_type: str) -> List[str]:
        """
        List all strategies for a given type.
        
        Args:
            strategy_type: Strategy type
            
        Returns:
            List of strategy names
        """
        return list(self._strategies_by_type.get(strategy_type, {}).keys())
