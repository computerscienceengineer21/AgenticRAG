"""Tests for BGE-M3 + Chroma retrieval with mocked embeddings."""

import numpy as np
import pytest

from packages.core.context import ExecutionContext
from packages.retrieval.retrieval_agent import RetrievalAgent
from packages.retrieval.vector_store.chroma_store import ChromaVectorStore
from packages.shared.types import Chunk, Query


class _MockEmbedder:
    def encode_documents(self, texts: list[str]) -> np.ndarray:
        dim = 8
        out = []
        for text in texts:
            seed = sum(ord(c) for c in text) % 97 or 1
            vec = np.array([(seed + i) / 100.0 for i in range(dim)], dtype=np.float32)
            out.append(vec)
        return np.stack(out)

    def encode_query(self, text: str) -> np.ndarray:
        return self.encode_documents([text])[0]


@pytest.fixture
def chroma_store(tmp_path) -> ChromaVectorStore:
    store = ChromaVectorStore(
        collection_name="test_bge",
        persist_directory=tmp_path / "chroma",
        embedder=_MockEmbedder(),
    )
    chunks = [
        Chunk(id="c1", content="hybrid BM25 alpha fusion", document_id="d1", chunk_index=0),
        Chunk(id="c2", content="agentic RAG pipeline planner", document_id="d2", chunk_index=0),
    ]
    store.index_chunks(chunks)
    return store


@pytest.fixture
def context(chroma_store: ChromaVectorStore) -> ExecutionContext:
    ctx = ExecutionContext()
    ctx.metadata["vector_store"] = chroma_store
    return ctx


@pytest.fixture
def agent() -> RetrievalAgent:
    return RetrievalAgent.create_with_defaults()


@pytest.mark.asyncio
async def test_dense_bge_m3_retrieval(agent, context):
    query = Query(id="q1", text="BM25 hybrid fusion")
    result = await agent.retrieve(query, strategy="dense_bge_m3", top_k=2, context=context)

    assert len(result.chunks) == 2
    assert {c.id for c in result.chunks} == {"c1", "c2"}
    assert result.metadata.get("embedding_model") == "BAAI/bge-m3"
