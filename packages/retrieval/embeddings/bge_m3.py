"""BAAI/bge-m3 multilingual dense embeddings via FlagEmbedding."""

from __future__ import annotations

from typing import Any, List, Optional

import numpy as np

_MODEL_NAME = "BAAI/bge-m3"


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
        device: Optional[str] = None,
        use_fp16: bool = True,
        batch_size: int = 12,
        max_length: int = 8192,
    ) -> None:
        self.model_name = model_name
        self.device = device
        self.use_fp16 = use_fp16
        self.batch_size = batch_size
        self.max_length = max_length
        self._model: Any = None

    @classmethod
    def get_shared(
        cls,
        model_name: str = _MODEL_NAME,
        **kwargs: Any,
    ) -> "BgeM3Embedder":
        key = f"{model_name}:{kwargs.get('device')}:{kwargs.get('use_fp16', True)}"
        if key not in cls._shared:
            cls._shared[key] = cls(model_name, **kwargs)
        return cls._shared[key]

    def _load_model(self) -> None:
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

    def encode_documents(self, texts: List[str]) -> np.ndarray:
        """Encode passages; returns (n, dim) float32 array."""
        if not texts:
            return np.zeros((0, 0), dtype=np.float32)
        self._load_model()
        output = self._model.encode(
            texts,
            batch_size=self.batch_size,
            max_length=self.max_length,
        )
        vectors = output["dense_vecs"]
        return np.asarray(vectors, dtype=np.float32)

    def encode_query(self, text: str) -> np.ndarray:
        """Encode a single query (BGE-M3 uses the same encoder for queries)."""
        return self.encode_documents([text])[0]
