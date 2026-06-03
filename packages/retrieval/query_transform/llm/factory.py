"""Factory for creating LLM clients from configuration."""

from __future__ import annotations

from typing import Dict, Type

from packages.retrieval.query_transform.llm.base import BaseLLMClient
from packages.retrieval.query_transform.schemas import LLMProviderConfig


class LLMClientFactory:
    """
    Creates ``BaseLLMClient`` instances from ``LLMProviderConfig``.

    New providers are registered via ``register()`` — no source changes needed.

    Usage::

        factory = LLMClientFactory()
        client = factory.create(config)
    """

    _registry: Dict[str, Type[BaseLLMClient]] = {}

    @classmethod
    def register(cls, provider_name: str, client_class: Type[BaseLLMClient]) -> None:
        """
        Register a new LLM provider.

        Args:
            provider_name: Identifier used in ``LLMProviderConfig.provider``.
            client_class:  Concrete ``BaseLLMClient`` subclass.
        """
        cls._registry[provider_name] = client_class

    @classmethod
    def create(cls, config: LLMProviderConfig) -> BaseLLMClient:
        """
        Instantiate the appropriate client for the given config.

        Args:
            config: LLM provider configuration.

        Returns:
            Configured ``BaseLLMClient`` instance.

        Raises:
            ValueError: If the provider is not registered.
        """
        client_class = cls._registry.get(config.provider)
        if client_class is None:
            available = list(cls._registry.keys())
            raise ValueError(
                f"Unknown LLM provider '{config.provider}'. "
                f"Available: {available}. "
                "Register new providers with LLMClientFactory.register()."
            )
        return client_class(config)

    @classmethod
    def available_providers(cls) -> list[str]:
        """Return list of registered provider names."""
        return list(cls._registry.keys())


# ---------------------------------------------------------------------------
# Register built-in providers
# ---------------------------------------------------------------------------

def _register_defaults() -> None:
    from packages.retrieval.query_transform.llm.openai_client import OpenAILLMClient
    from packages.retrieval.query_transform.llm.anthropic_client import AnthropicLLMClient
    from packages.retrieval.query_transform.llm.ollama_client import OllamaLLMClient

    LLMClientFactory.register("openai", OpenAILLMClient)
    LLMClientFactory.register("anthropic", AnthropicLLMClient)
    LLMClientFactory.register("ollama", OllamaLLMClient)


_register_defaults()
