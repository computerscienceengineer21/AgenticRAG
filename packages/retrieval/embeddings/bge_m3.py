"""BGE-M3 multilingual dense embeddings via Ollama or local FlagEmbedding."""

from __future__ import annotations

import os
import socket
from typing import Any, List, Optional

import httpx
import numpy as np

_MODEL_NAME = "bge-m3"
_DEFAULT_BASE_URL = "http://localhost:11434"


class BgeM3Embedder:
    """
    Lazy-loaded BGE-M3 encoder (dense vectors).

    Requires: ``pip install FlagEmbedding``
    """

    _shared: dict[str, "BgeM3Embedder"] = {}

    def __init__(
        self,
        model_name: str = _MODEL_NAME,
        *,
        base_url: Optional[str] = None,
        provider: Optional[str] = None,
        device: Optional[str] = None,
        use_fp16: bool = True,
        batch_size: int = 12,
        max_length: int = 8192,
    ) -> None:
        self.model_name = model_name
        self.base_url = base_url or os.getenv("OLLAMA_EMBEDDING_BASE_URL") or os.getenv(
            "OLLAMA_BASE_URL",
            _DEFAULT_BASE_URL,
        )
        configured_provider = provider or os.getenv("OLLAMA_EMBEDDING_PROVIDER", "ollama")
        self.provider = str(configured_provider).strip().lower() or "ollama"
        self.device = device
        self.use_fp16 = use_fp16
        self.batch_size = batch_size
        self.max_length = max_length
        self._model: Any = None
        self._client: httpx.Client | None = None

    @classmethod
    def get_shared(
        cls,
        model_name: str = _MODEL_NAME,
        **kwargs: Any,
    ) -> "BgeM3Embedder":
        key = (
            f"{kwargs.get('provider') or os.getenv('OLLAMA_EMBEDDING_PROVIDER', 'ollama')}:"
            f"{kwargs.get('base_url') or os.getenv('OLLAMA_EMBEDDING_BASE_URL') or os.getenv('OLLAMA_BASE_URL', _DEFAULT_BASE_URL)}:"
            f"{model_name}:{kwargs.get('device')}:{kwargs.get('use_fp16', True)}"
        )
        if key not in cls._shared:
            cls._shared[key] = cls(model_name, **kwargs)
        return cls._shared[key]

    def _load_local_model(self) -> None:
        if self._model is not None:
            return
        try:
            from FlagEmbedding import BGEM3FlagModel
        except ImportError as exc:
            raise ImportError(
                "BGE-M3 requires FlagEmbedding. Install with: pip install FlagEmbedding"
            ) from exc

        model_kwargs: dict[str, Any] = {"use_fp16": self.use_fp16}
        if self.device:
            model_kwargs["device"] = self.device
        self._model = BGEM3FlagModel(self.model_name, **model_kwargs)

    def _ollama_client(self) -> httpx.Client:
        if self._client is None:
            self._client = httpx.Client(timeout=60.0)
        return self._client

    def _ollama_model_name(self) -> str:
        configured = str(os.getenv("OLLAMA_EMBEDDING_MODEL", "")).strip()
        if configured:
            return configured

        normalized = self.model_name.strip()
        if normalized.lower() in {"baai/bge-m3", "bge-m3"}:
            return "bge-m3"
        return normalized

    def _encode_with_ollama(self, texts: List[str]) -> np.ndarray:
        url = self.base_url.rstrip("/") + "/api/embed"
        payload = {
            "model": self._ollama_model_name(),
            "input": texts,
        }
        try:
            response = self._ollama_client().post(url, json=payload)
        except httpx.ConnectError as exc:
            cause = exc.__cause__
            if isinstance(cause, socket.gaierror):
                raise RuntimeError(
                    f"Could not resolve Ollama embedding host for {self.base_url}. "
                    "Check OLLAMA_EMBEDDING_BASE_URL and ensure the EC2 hostname or IP is valid."
                ) from exc
            raise RuntimeError(
                f"Could not connect to Ollama embedding endpoint at {self.base_url}. "
                "Check OLLAMA_EMBEDDING_BASE_URL, network reachability, and TLS configuration."
            ) from exc
        response.raise_for_status()
        data = response.json()
        embeddings = data.get("embeddings")
        if not isinstance(embeddings, list):
            raise ValueError("Ollama embedding response missing 'embeddings' list")
        return np.asarray(embeddings, dtype=np.float32)

    def encode_documents(self, texts: List[str]) -> np.ndarray:
        """Encode passages; returns (n, dim) float32 array."""
        if not texts:
            return np.zeros((0, 0), dtype=np.float32)
        if self.provider == "ollama":
            return self._encode_with_ollama(texts)

        self._load_local_model()
        output = self._model.encode(texts, batch_size=self.batch_size, max_length=self.max_length)
        return np.asarray(output["dense_vecs"], dtype=np.float32)

    def encode_query(self, text: str) -> np.ndarray:
        """Encode a single query (BGE-M3 uses the same encoder for queries)."""
        return self.encode_documents([text])[0]
