"""Dense (bag-of-words cosine) retrieval — no external API required."""

from __future__ import annotations

from collections import Counter
from typing import Dict, List, Tuple

import numpy as np

from packages.core.context import ExecutionContext
from packages.retrieval.corpus_store import InMemoryCorpusStore
from packages.retrieval.strategies.base import RetrievalStrategy
from packages.shared.types import Chunk, Query, RetrievalResult


class DenseRetrieval(RetrievalStrategy):
    """Cosine similarity over TF-weighted bag-of-words vectors."""

    def __init__(self, config: dict) -> None:
        super().__init__(config)
        self.name = "dense"

    async def execute(self, input_data: Query, context: ExecutionContext) -> RetrievalResult:
        corpus = self._corpus(context)
        query_vec = self._vectorize(input_data.text, corpus)
        ranked: List[Tuple[Chunk, float]] = []

        for chunk in corpus.chunks:
            chunk_vec = self._vectorize(chunk.content, corpus)
            score = self._cosine(query_vec, chunk_vec)
            ranked.append((chunk, score))

        ranked.sort(key=lambda x: x[1], reverse=True)
        return self._build_result(ranked, strategy=self.name)

    @staticmethod
    def _vectorize(text: str, corpus: InMemoryCorpusStore) -> Dict[str, float]:
        tokens = corpus.tokenize(text)
        counts = Counter(tokens)
        n_docs = corpus.num_docs or 1
        vec: Dict[str, float] = {}
        for term, tf in counts.items():
            df = corpus.document_frequency.get(term, 0)
            idf = np.log((n_docs + 1) / (df + 1)) + 1.0
            vec[term] = float(tf) * idf
        return vec

    @staticmethod
    def _cosine(a: Dict[str, float], b: Dict[str, float]) -> float:
        if not a or not b:
            return 0.0
        dot = sum(a.get(k, 0.0) * b.get(k, 0.0) for k in set(a) | set(b))
        norm_a = np.sqrt(sum(v * v for v in a.values()))
        norm_b = np.sqrt(sum(v * v for v in b.values()))
        if norm_a < 1e-12 or norm_b < 1e-12:
            return 0.0
        return float(dot / (norm_a * norm_b))
