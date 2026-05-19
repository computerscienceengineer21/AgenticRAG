"""Anthropic LLM client implementation."""

from __future__ import annotations

from typing import Any, Optional

import structlog

from packages.retrieval.query_transform.llm.base import BaseLLMClient, LLMResponse
from packages.retrieval.query_transform.schemas import LLMProviderConfig

logger = structlog.get_logger(__name__)


class AnthropicLLMClient(BaseLLMClient):
    """
    LLM client backed by the Anthropic Messages API.

    Uses ``anthropic.AsyncAnthropic`` for non-blocking I/O.
    """

    def __init__(self, config: LLMProviderConfig) -> None:
        super().__init__(config)
        self._client: Any = None

    def _get_client(self) -> Any:
        if self._client is None:
            try:
                from anthropic import AsyncAnthropic  # type: ignore[import]

                self._client = AsyncAnthropic()
            except ImportError as exc:
                raise ImportError(
                    "anthropic package is required for AnthropicLLMClient."
                ) from exc
        return self._client

    async def complete(
        self,
        prompt: str,
        system_prompt: Optional[str] = None,
        **kwargs: Any,
    ) -> LLMResponse:
        """Call Anthropic Messages API and return a normalised response."""
        client = self._get_client()

        params: dict[str, Any] = {
            "model": kwargs.get("model", self.config.model),
            "max_tokens": kwargs.get("max_tokens", self.config.max_tokens),
            "messages": [{"role": "user", "content": prompt}],
        }
        if system_prompt:
            params["system"] = system_prompt

        logger.debug("anthropic_request", model=params["model"])

        response = await client.messages.create(**params)
        content = response.content[0].text if response.content else ""

        return LLMResponse(
            content=content,
            tokens_used=(response.usage.input_tokens + response.usage.output_tokens)
            if response.usage
            else 0,
            model=response.model,
            finish_reason=response.stop_reason or "stop",
        )
