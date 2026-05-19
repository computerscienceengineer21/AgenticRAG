"""
Provider-agnostic LLM client interface.

All tools call ``BaseLLMClient.complete()`` — they never import
provider-specific SDKs directly.  This keeps tools framework-independent
and makes provider swapping a configuration change, not a code change.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Dict, List, Optional, Type

from pydantic import BaseModel

from packages.retrieval.query_transform.schemas import LLMProviderConfig


class LLMResponse(BaseModel):
    """Normalised response from any LLM provider."""

    content: str
    tokens_used: int = 0
    model: str = ""
    finish_reason: str = "stop"
    raw: Optional[Dict[str, Any]] = None


class BaseLLMClient(ABC):
    """
    Abstract LLM client.

    Implementations wrap a specific provider (OpenAI, Anthropic, local)
    and expose a single ``complete()`` method.

    Structured output is handled via ``complete_structured()``, which
    validates the response against a Pydantic model and retries on
    parse failures.
    """

    def __init__(self, config: LLMProviderConfig) -> None:
        self.config = config

    @abstractmethod
    async def complete(
        self,
        prompt: str,
        system_prompt: Optional[str] = None,
        **kwargs: Any,
    ) -> LLMResponse:
        """
        Send a prompt and return a text completion.

        Args:
            prompt:        User-turn content.
            system_prompt: Optional system instruction.
            **kwargs:      Provider-specific overrides (temperature, etc.).

        Returns:
            LLMResponse with normalised content and token counts.
        """
        raise NotImplementedError

    async def complete_structured(
        self,
        prompt: str,
        output_schema: Type[BaseModel],
        system_prompt: Optional[str] = None,
        max_retries: int = 3,
        **kwargs: Any,
    ) -> BaseModel:
        """
        Complete and parse the response into a Pydantic model.

        Retries up to ``max_retries`` times on JSON / validation errors.

        Args:
            prompt:        User-turn content.
            output_schema: Pydantic model class to parse into.
            system_prompt: Optional system instruction.
            max_retries:   Number of retry attempts on parse failure.
            **kwargs:      Provider-specific overrides.

        Returns:
            Validated Pydantic model instance.

        Raises:
            ValueError: If all retries are exhausted.
        """
        import json

        last_error: Optional[Exception] = None

        for attempt in range(1, max_retries + 1):
            response = await self.complete(prompt, system_prompt=system_prompt, **kwargs)
            try:
                # Strip markdown code fences if present
                raw = response.content.strip()
                if raw.startswith("```"):
                    raw = raw.split("\n", 1)[-1].rsplit("```", 1)[0].strip()
                data = json.loads(raw)
                return output_schema.model_validate(data)
            except Exception as exc:  # noqa: BLE001
                last_error = exc
                if attempt < max_retries:
                    # Append correction instruction and retry
                    prompt = (
                        f"{prompt}\n\n"
                        f"Your previous response could not be parsed: {exc}. "
                        "Please respond with valid JSON only, no markdown."
                    )

        raise ValueError(
            f"LLM structured output failed after {max_retries} attempts: {last_error}"
        )
