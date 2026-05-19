"""OpenAI LLM client implementation."""

from __future__ import annotations

from typing import Any, Optional

import structlog

from packages.retrieval.query_transform.llm.base import BaseLLMClient, LLMResponse
from packages.retrieval.query_transform.schemas import LLMProviderConfig

logger = structlog.get_logger(__name__)


class OpenAILLMClient(BaseLLMClient):
    """
    LLM client backed by the OpenAI Chat Completions API.

    Uses ``openai.AsyncOpenAI`` for non-blocking I/O.
    Retries are handled by the base class ``complete_structured()``.
    """

    def __init__(self, config: LLMProviderConfig) -> None:
        super().__init__(config)
        self._client: Any = None  # lazy-initialised

    def _get_client(self) -> Any:
        """Lazy-initialise the AsyncOpenAI client."""
        if self._client is None:
            try:
                from openai import AsyncOpenAI  # type: ignore[import]

                self._client = AsyncOpenAI()
            except ImportError as exc:
                raise ImportError(
                    "openai package is required for OpenAILLMClient. "
                    "Install it with: pip install openai"
                ) from exc
        return self._client

    async def complete(
        self,
        prompt: str,
        system_prompt: Optional[str] = None,
        **kwargs: Any,
    ) -> LLMResponse:
        """Call OpenAI Chat Completions and return a normalised response."""
        client = self._get_client()

        messages = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": prompt})

        params: dict[str, Any] = {
            "model": kwargs.get("model", self.config.model),
            "temperature": kwargs.get("temperature", self.config.temperature),
            "max_tokens": kwargs.get("max_tokens", self.config.max_tokens),
            "messages": messages,
        }

        logger.debug("openai_request", model=params["model"], prompt_len=len(prompt))

        response = await client.chat.completions.create(**params)
        choice = response.choices[0]

        return LLMResponse(
            content=choice.message.content or "",
            tokens_used=response.usage.total_tokens if response.usage else 0,
            model=response.model,
            finish_reason=choice.finish_reason or "stop",
            raw=response.model_dump(),
        )
