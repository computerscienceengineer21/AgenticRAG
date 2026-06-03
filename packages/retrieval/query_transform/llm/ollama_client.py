"""Ollama LLM client implementation."""

from __future__ import annotations

import json
from typing import Any, Optional

import structlog

from packages.retrieval.query_transform.llm.base import BaseLLMClient, LLMResponse
from packages.retrieval.query_transform.schemas import LLMProviderConfig

logger = structlog.get_logger(__name__)


class OllamaLLMClient(BaseLLMClient):
    """
    LLM client backed by an Ollama-compatible chat endpoint.

    Uses ``httpx.AsyncClient`` against ``/api/chat`` on the configured base URL.
    """

    def __init__(self, config: LLMProviderConfig) -> None:
        super().__init__(config)
        self._client: Any = None

    def _get_client(self) -> Any:
        if self._client is None:
            try:
                import httpx  # type: ignore[import]
            except ImportError as exc:
                raise ImportError(
                    "httpx is required for OllamaLLMClient. Install it with: pip install httpx"
                ) from exc

            self._client = httpx.AsyncClient(timeout=self.config.timeout_seconds)
        return self._client

    async def complete(
        self,
        prompt: str,
        system_prompt: Optional[str] = None,
        **kwargs: Any,
    ) -> LLMResponse:
        client = self._get_client()
        base_url = str(kwargs.get("base_url") or self.config.model_extra.get("base_url") or "http://localhost:11434")
        model = kwargs.get("model", self.config.model)
        temperature = kwargs.get("temperature", self.config.temperature)
        max_tokens = kwargs.get("max_tokens", self.config.max_tokens)

        payload: dict[str, Any] = {
            "model": model,
            "messages": [],
            "stream": False,
            "options": {
                "temperature": temperature,
                "num_predict": max_tokens,
            },
        }
        if system_prompt:
            payload["messages"].append({"role": "system", "content": system_prompt})
        payload["messages"].append({"role": "user", "content": prompt})

        url = base_url.rstrip("/") + "/api/chat"
        logger.debug("ollama_request", model=model, base_url=base_url, prompt_len=len(prompt))

        response = await client.post(url, json=payload)
        response.raise_for_status()
        data = response.json()

        message = data.get("message") or {}
        content = str(message.get("content") or "")
        tokens_used = 0
        usage = data.get("usage") or {}
        if isinstance(usage, dict):
            tokens_used = int(usage.get("total_tokens") or 0)

        return LLMResponse(
            content=content,
            tokens_used=tokens_used,
            model=str(data.get("model") or model),
            finish_reason=str(data.get("done_reason") or "stop"),
            raw=data,
        )
