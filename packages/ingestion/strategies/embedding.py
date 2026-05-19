"""Embedding strategy implementations."""

from abc import abstractmethod
from typing import Dict, List, Any

from packages.core.context import ExecutionContext
from packages.core.strategies.base import Strategy
from packages.shared.types import Chunk


class EmbeddingStrategy(Strategy[List[Chunk], List[Chunk]]):
    """Abstract base class for embedding strategies."""

    @abstractmethod
    async def execute(
        self,
        input_data: List[Chunk],
        context: ExecutionContext,
    ) -> List[Chunk]:
        raise NotImplementedError


def _sentence_transformer_encode(model_name: str, device: str, task_prefix: str,
                                  batch_size: int, trust_remote_code: bool,
                                  chunks: List[Chunk]) -> List[Chunk]:
    """
    Shared helper: load a SentenceTransformer model and encode chunks.
    Runs synchronously — call via run_in_executor from async code.
    """
    try:
        from sentence_transformers import SentenceTransformer  # type: ignore
    except ImportError as exc:
        raise ImportError(
            "sentence-transformers is required.\n"
            "Install it with:  pip install sentence-transformers"
        ) from exc

    model = SentenceTransformer(model_name, trust_remote_code=trust_remote_code, device=device)
    texts = [f"{task_prefix}: {c.content}" if task_prefix else c.content for c in chunks]
    vectors = model.encode(
        texts,
        batch_size=batch_size,
        show_progress_bar=True,
        normalize_embeddings=True,
        convert_to_numpy=True,
    )
    for chunk, vector in zip(chunks, vectors):
        chunk.embedding = vector.tolist()
    return chunks


class OpenAIEmbedding(EmbeddingStrategy):
    """OpenAI embedding strategy (text-embedding-3-small/large)."""

    def __init__(self, config: Dict[str, Any]) -> None:
        super().__init__(name="openai", config=config)
        self.model = config.get("model", "text-embedding-3-small")
        self.batch_size = config.get("batch_size", 100)

    async def execute(self, input_data: List[Chunk], context: ExecutionContext) -> List[Chunk]:
        raise NotImplementedError("OpenAI embedding not yet implemented")


class BGEEmbedding(EmbeddingStrategy):
    """
    BGE English embedding strategy.

    Supports: BAAI/bge-small-en-v1.5, BAAI/bge-base-en-v1.5, BAAI/bge-large-en-v1.5
    Default : BAAI/bge-base-en-v1.5
    """

    def __init__(self, config: Dict[str, Any]) -> None:
        super().__init__(name="bge", config=config)
        self.model_name: str = config.get("model_name", "BAAI/bge-base-en-v1.5")
        self.device: str = config.get("device", "cpu")
        self.batch_size: int = int(config.get("batch_size", 32))
        # BGE English models use this instruction prefix for retrieval
        self.task_prefix: str = config.get("task_prefix", "Represent this sentence for searching relevant passages:")

    async def execute(self, input_data: List[Chunk], context: ExecutionContext) -> List[Chunk]:
        import asyncio
        if not input_data:
            return input_data
        loop = asyncio.get_event_loop()
        return await loop.run_in_executor(
            None,
            lambda: _sentence_transformer_encode(
                self.model_name, self.device, self.task_prefix,
                self.batch_size, False, input_data,
            ),
        )


class QwenEmbedding(EmbeddingStrategy):
    """Qwen embedding strategy (stub)."""

    def __init__(self, config: Dict[str, Any]) -> None:
        super().__init__(name="qwen", config=config)
        self.model_name = config.get("model_name", "Qwen/Qwen-Embedding")

    async def execute(self, input_data: List[Chunk], context: ExecutionContext) -> List[Chunk]:
        raise NotImplementedError("Qwen embedding not yet implemented")


class NomicEmbedding(EmbeddingStrategy):
    """
    Nomic embedding strategy.

    Uses nomic-ai/nomic-embed-text-v1.5 via sentence-transformers (local,
    no API key required).  Produces 768-dim unit vectors.

    Config keys:
        model_name  (str)  default: "nomic-ai/nomic-embed-text-v1.5"
        task_prefix (str)  default: "search_document"
        batch_size  (int)  default: 32
        device      (str)  "cpu" | "cuda" | "mps"  (default: "cpu")
    """

    def __init__(self, config: Dict[str, Any]) -> None:
        super().__init__(name="nomic", config=config)
        self.model_name: str = config.get("model_name", "nomic-ai/nomic-embed-text-v1.5")
        self.task_prefix: str = config.get("task_prefix", "search_document")
        self.batch_size: int = int(config.get("batch_size", 32))
        self.device: str = config.get("device", "cpu")
        self._model = None

    def _load_model(self):
        if self._model is None:
            try:
                from sentence_transformers import SentenceTransformer  # type: ignore
            except ImportError as exc:
                raise ImportError(
                    "sentence-transformers is required for NomicEmbedding.\n"
                    "Install it with:  pip install sentence-transformers"
                ) from exc
            self._model = SentenceTransformer(
                self.model_name, trust_remote_code=True, device=self.device,
            )
        return self._model

    async def execute(self, input_data: List[Chunk], context: ExecutionContext) -> List[Chunk]:
        import asyncio
        if not input_data:
            return input_data
        model = self._load_model()
        texts = [f"{self.task_prefix}: {chunk.content}" for chunk in input_data]
        loop = asyncio.get_event_loop()
        vectors = await loop.run_in_executor(
            None,
            lambda: model.encode(
                texts,
                batch_size=self.batch_size,
                show_progress_bar=True,
                normalize_embeddings=True,
                convert_to_numpy=True,
            ),
        )
        for chunk, vector in zip(input_data, vectors):
            chunk.embedding = vector.tolist()
        return input_data


class BGEMultilingualEmbedding(EmbeddingStrategy):
    """
    BAAI/bge-m3 — the converging embedding model in the ingestion pipeline.

    This is the final embedding model used for ALL documents (both English
    and multilingual paths converge here as shown in the diagram).

    Why bge-m3:
    - Supports 100+ languages
    - Dense + sparse + ColBERT retrieval in one model
    - 8192 token context window
    - Strong performance on MTEB multilingual benchmarks

    Config keys:
        model_name  (str)  default: "BAAI/bge-m3"
        batch_size  (int)  default: 16  (larger model, smaller batches)
        device      (str)  "cpu" | "cuda" | "mps"  (default: "cpu")
    """

    def __init__(self, config: Dict[str, Any]) -> None:
        super().__init__(name="bge_multilingual", config=config)
        self.model_name: str = config.get("model_name", "BAAI/bge-m3")
        self.batch_size: int = int(config.get("batch_size", 16))
        self.device: str = config.get("device", "cpu")
        self._model = None

    def _load_model(self):
        if self._model is None:
            try:
                from sentence_transformers import SentenceTransformer  # type: ignore
            except ImportError as exc:
                raise ImportError(
                    "sentence-transformers is required.\n"
                    "Install it with:  pip install sentence-transformers"
                ) from exc
            self._model = SentenceTransformer(
                self.model_name, trust_remote_code=True, device=self.device,
            )
        return self._model

    async def execute(self, input_data: List[Chunk], context: ExecutionContext) -> List[Chunk]:
        import asyncio
        if not input_data:
            return input_data
        model = self._load_model()
        texts = [chunk.content for chunk in input_data]
        loop = asyncio.get_event_loop()
        vectors = await loop.run_in_executor(
            None,
            lambda: model.encode(
                texts,
                batch_size=self.batch_size,
                show_progress_bar=True,
                normalize_embeddings=True,
                convert_to_numpy=True,
            ),
        )
        for chunk, vector in zip(input_data, vectors):
            chunk.embedding = vector.tolist()
        return input_data
